"""Measure simultaneous authenticated chat requests against a beta deployment.

The input file contains throwaway beta test accounts, one account per client. Its
contents and every response body are deliberately excluded from reports and logs.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.cookiejar
import json
import math
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPCookieProcessor, Request, build_opener

DEFAULT_MESSAGE = "Explain one practical check for a basic engineering calculation."
MAX_RESPONSE_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True)
class UserCredential:
    email: str
    password: str


@dataclass(frozen=True)
class Sample:
    status: str
    elapsed_seconds: float
    first_token_seconds: float | None


def load_users(path: str | Path, expected: int) -> list[UserCredential]:
    """Read a private credential file and require one account per concurrent user."""
    try:
        records = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Could not read the load-test users JSON file.") from exc
    if not isinstance(records, list) or len(records) != expected:
        raise ValueError(f"The users file must contain exactly {expected} test accounts.")
    users = []
    for record in records:
        if (not isinstance(record, dict) or not isinstance(record.get("email"), str)
                or not isinstance(record.get("password"), str)
                or not record["email"].strip() or not record["password"]):
            raise ValueError("Every test account needs a non-empty email and password.")
        users.append(UserCredential(record["email"], record["password"]))
    if len({user.email.casefold() for user in users}) != expected:
        raise ValueError("Each concurrent client must use a distinct test account.")
    return users


def safe_target(url: str) -> str:
    """Remove URL credentials, query values, and fragments before writing reports."""
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError("Base URL must be an absolute http or https URL.")
    host = parts.hostname or ""
    if parts.port:
        host += f":{parts.port}"
    return urlunsplit((parts.scheme, host, parts.path.rstrip("/"), "", ""))


class ChatClient:
    """One cookie-isolated client for one pre-created test account."""

    def __init__(self, base_url: str, opener: Callable | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.cookies = http.cookiejar.CookieJar()
        self.opener = opener or build_opener(HTTPCookieProcessor(self.cookies))
        self.csrf = ""

    def _json_request(self, method: str, path: str, payload: dict | None = None,
                      csrf: str = "") -> tuple[int, dict]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Accept": "application/json", "User-Agent": "MedhaBetaLoadTest/1.0"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        if csrf:
            headers["X-CSRF-Token"] = csrf
        request = Request(self.base_url + path, data=data, headers=headers, method=method)
        with self.opener.open(request, timeout=20) as response:
            raw = response.read(64 * 1024 + 1)
            if len(raw) > 64 * 1024:
                raise ValueError("Unexpectedly large authentication response.")
            return response.status, json.loads(raw or b"{}")

    def login(self, user: UserCredential) -> None:
        status, csrf_body = self._json_request("GET", "/api/auth/csrf")
        if status != 200 or not isinstance(csrf_body.get("csrf_token"), str):
            raise RuntimeError("CSRF bootstrap failed")
        status, session = self._json_request(
            "POST", "/api/auth/login", {"email": user.email, "password": user.password},
            csrf_body["csrf_token"],
        )
        if status != 200 or not isinstance(session.get("csrf_token"), str):
            raise RuntimeError("Login failed")
        self.csrf = session["csrf_token"]

    def chat(self, message: str) -> Sample:
        request = Request(
            self.base_url + "/api/chat",
            data=json.dumps({"message": message}).encode("utf-8"),
            headers={"Accept": "text/event-stream", "Content-Type": "application/json",
                     "X-CSRF-Token": self.csrf, "User-Agent": "MedhaBetaLoadTest/1.0"},
            method="POST",
        )
        started = time.perf_counter()
        first_token: float | None = None
        total = 0
        has_done = False
        try:
            with self.opener.open(request, timeout=90) as response:
                status = response.status
                while True:
                    chunk = response.read(8192)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_RESPONSE_BYTES:
                        return Sample("response_too_large", time.perf_counter() - started, first_token)
                    if first_token is None and b"event: token" in chunk:
                        first_token = time.perf_counter() - started
                    has_done = has_done or b"event: done" in chunk
                elapsed = time.perf_counter() - started
                return Sample("ok" if 200 <= status < 300 and has_done else f"http_{status}_incomplete",
                              elapsed, first_token)
        except HTTPError as exc:
            # Do not include the server's body or exception text; both may contain user data.
            return Sample(f"http_{exc.code}", time.perf_counter() - started, first_token)
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            return Sample(type(exc).__name__, time.perf_counter() - started, first_token)

    def logout(self) -> None:
        try:
            self._json_request("POST", "/api/auth/logout", {}, self.csrf)
        except Exception:
            # The measurement result is primary; expiry remains bounded by session policy.
            return


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    return sorted(values)[max(0, math.ceil(fraction * len(values)) - 1)]


def run_load(users: list[UserCredential], base_url: str, message: str = DEFAULT_MESSAGE,
             timeout: float = 90.0) -> dict:
    """Login test accounts first, then synchronize their chat requests at one barrier."""
    clients = [ChatClient(base_url) for _ in users]
    barrier = threading.Barrier(len(users), timeout=timeout)

    def worker(index: int) -> Sample:
        client, user = clients[index], users[index]
        login_error = None
        try:
            client.login(user)
        except Exception as exc:
            login_error = type(exc).__name__
        try:
            barrier.wait()
        except threading.BrokenBarrierError:
            client.logout()
            return Sample("barrier_timeout", 0.0, None)
        if login_error:
            return Sample(f"login_{login_error}", 0.0, None)
        result = client.chat(message)
        client.logout()
        return result

    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(users)) as pool:
        samples = list(pool.map(worker, range(len(users))))
    wall = time.perf_counter() - started
    ok = sum(sample.status == "ok" for sample in samples)
    latencies = [sample.elapsed_seconds for sample in samples if sample.status == "ok"]
    first_tokens = [sample.first_token_seconds for sample in samples
                    if sample.status == "ok" and sample.first_token_seconds is not None]
    errors: dict[str, int] = {}
    for sample in samples:
        if sample.status != "ok":
            errors[sample.status] = errors.get(sample.status, 0) + 1
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "target": safe_target(base_url), "concurrent_users": len(users),
        "requests": len(samples), "successes": ok, "errors": len(samples) - ok,
        "error_rate": (len(samples) - ok) / len(samples), "wall_seconds": round(wall, 6),
        "latency_seconds": {"p50": _percentile(latencies, 0.50), "p95": _percentile(latencies, 0.95)},
        "time_to_first_token_seconds": {"p50": _percentile(first_tokens, 0.50),
                                         "p95": _percentile(first_tokens, 0.95)},
        "error_types": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure simultaneous authenticated Medha chat requests.")
    parser.add_argument("--base-url", default=os.getenv("MEDHA_LOADTEST_BASE_URL"), required=not os.getenv("MEDHA_LOADTEST_BASE_URL"))
    parser.add_argument("--users-file", required=True, help="Private JSON file with distinct test account email/password pairs")
    parser.add_argument("--users", type=int, default=50, help="Number of simultaneous test users (default: 50)")
    parser.add_argument("--out", default="reports/loadtest.json")
    parser.add_argument("--timeout", type=float, default=90.0)
    args = parser.parse_args(argv)
    if args.users < 1 or args.timeout <= 0:
        parser.error("--users and --timeout must be positive")
    try:
        users = load_users(args.users_file, args.users)
        result = run_load(users, args.base_url, timeout=args.timeout)
    except ValueError as exc:
        parser.error(str(exc))
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Completed {result['requests']} requests: {result['successes']} succeeded, "
          f"{result['errors']} failed ({result['error_rate']:.1%}); wrote {output}")
    return 0 if result["error_rate"] < 0.01 else 1


if __name__ == "__main__":
    raise SystemExit(main())
