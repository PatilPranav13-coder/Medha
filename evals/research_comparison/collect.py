"""Collect one participant's answers from an explicitly configured endpoint."""
from __future__ import annotations

import argparse
import ipaddress
import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from .protocol import digest, rows


ANTHROPIC = "https://api.anthropic.com/v1/messages"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("The evaluation endpoint redirected the request.")


def chat_url(base: str) -> str:
    parsed = urlsplit(base)
    host = parsed.hostname or ""
    try:
        local = ipaddress.ip_address(host).is_loopback
    except ValueError:
        local = host == "localhost"
    if (not host or parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment
            or (parsed.scheme != "https" and not (parsed.scheme == "http" and local))):
        raise ValueError("Use an HTTPS API base, or HTTP on loopback for a local model.")
    return base.rstrip("/") + "/chat/completions"


def checked_packets(path: Path) -> list[dict]:
    packets = rows(path)
    ids = set()
    for row in packets:
        unsigned = {key: value for key, value in row.items() if key != "request_sha256"}
        messages = row.get("messages")
        fields = {"id", "messages", "max_output_tokens", "max_output_words", "tools", "attempts", "request_sha256"}
        if (set(row) != fields or not isinstance(row.get("id"), str) or not row["id"] or row["id"] in ids
                or row.get("request_sha256") != digest(unsigned)
                or row.get("tools") != [] or row.get("attempts") != 1
                or type(row.get("max_output_tokens")) is not int or not 0 < row["max_output_tokens"] <= 16384
                or type(row.get("max_output_words")) is not int or not 0 < row["max_output_words"] <= 4096
                or not isinstance(messages, list) or len(messages) != 2
                or [m.get("role") for m in messages if isinstance(m, dict)] != ["system", "user"]
                or any(set(m) != {"role", "content"} or not isinstance(m.get("content"), str)
                       or not m["content"] for m in messages)):
            raise ValueError("Invalid, duplicated or modified research request packet.")
        ids.add(row["id"])
    if not packets:
        raise ValueError("No request packets supplied.")
    return packets


def exchange(url: str, headers: dict, payload: dict, timeout: int) -> dict:
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                     headers={"Content-Type": "application/json", **headers})
    with urllib.request.build_opener(NoRedirect()).open(request, timeout=timeout) as response:
        raw = response.read(2_000_001)
    if len(raw) > 2_000_000:
        raise ValueError("Provider response exceeded the limit.")
    return json.loads(raw)


def collect(requests: Path, out: Path, *, provider: str, model: str, base_url: str = "",
            timeout: int = 120, send=exchange) -> tuple[int, int]:
    if timeout < 1 or not model.strip() or provider not in {"anthropic", "openai_compat"}:
        raise ValueError("Invalid participant settings.")
    packets = checked_packets(requests)
    if provider == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key or base_url:
            raise ValueError("Claude collection needs ANTHROPIC_API_KEY and uses the official Messages endpoint.")
        url, headers = ANTHROPIC, {"x-api-key": key, "anthropic-version": "2023-06-01"}
    else:
        url = chat_url(base_url)
        key = os.environ.get("MEDHA_BRAIN_API_KEY", "")
        headers = {"Authorization": "Bearer " + key} if key else {}
    errors = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    metadata = out.with_name(out.name + ".run.json")
    if metadata.exists() or metadata.is_symlink():
        raise FileExistsError("A collection receipt already exists for this output.")
    with out.open("x", encoding="utf-8", newline="\n") as stream, metadata.open("x", encoding="utf-8") as receipt:
        started = datetime.now(timezone.utc).isoformat()
        for packet in packets:
            messages = packet["messages"]
            payload = {"model": model, "max_tokens": packet["max_output_tokens"], "messages": messages}
            if provider == "anthropic":
                payload.update(system=messages[0]["content"], messages=messages[1:])
            result = {"id": packet["id"], "request_sha256": packet["request_sha256"], "answer": None,
                      "output_tokens": None, "error": None}
            try:
                response = send(url, headers, payload, timeout)
                if response["model"] != model:
                    raise ValueError("Exact model identity mismatch.")
                if provider == "anthropic":
                    answer = "\n".join(x["text"] for x in response["content"] if x["type"] == "text")
                    tokens = response["usage"]["output_tokens"]
                else:
                    answer = response["choices"][0]["message"]["content"]
                    tokens = response.get("usage", {}).get("completion_tokens")
                if not isinstance(answer, str) or not answer.strip() or (tokens is not None and
                        (type(tokens) is not int or tokens < 0)):
                    raise ValueError("Invalid provider completion.")
                result.update(answer=answer, output_tokens=tokens)
            except urllib.error.HTTPError as exc:
                result["error"] = f"http_{exc.code}"
            except (OSError, ValueError, IndexError, KeyError, TypeError):
                result["error"] = "provider_error"
            errors += result["error"] is not None
            # Preserve one attempt per case. Never include provider bodies or headers in error logs.
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
        json.dump({"provider": provider, "requested_and_verified_response_model": model,
                   "requests_sha256": digest(packets), "started_utc": started,
                   "finished_utc": datetime.now(timezone.utc).isoformat(), "attempted": len(packets),
                   "provider_errors": errors, "timeout_seconds": timeout,
                   "decoding": "provider defaults", "tools": []}, receipt, indent=2)
    return len(packets), errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--provider", choices=("anthropic", "openai_compat"), required=True)
    parser.add_argument("--model", required=True, help="Exact model identifier returned by the endpoint")
    parser.add_argument("--base-url", default="", help="OpenAI-compatible service API base, including /v1")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    try:
        count, errors = collect(**vars(args))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Collected {count} case outcomes with {errors} provider failures.")
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
