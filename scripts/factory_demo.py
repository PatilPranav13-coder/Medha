"""Submit or resume the task-manager acceptance case on a configured Nivaru deployment.

Set MEDHA_DEMO_SESSION to the signed-in owner's Nivaru session cookie value.
Use --run to resume monitoring a previous run, and --approve-plan after review.
This client never substitutes a model fixture or executes downloaded candidate code.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import UUID

EXAMPLE = ("Build a task management application with user registration, login, task creation, "
           "editing, deletion, due dates, priority labels and a dashboard.")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        # An authenticated project URL must never forward the cookie to a redirect destination.
        return None


def run(args: argparse.Namespace) -> int:
    origin = urlsplit(args.origin)
    if (origin.scheme not in {"http", "https"} or not origin.hostname or origin.username or origin.password
            or origin.query or origin.fragment or origin.path not in ("", "/")
            or (origin.scheme == "http" and origin.hostname not in {"localhost", "127.0.0.1", "::1"})):
        raise ValueError("Use a trusted HTTPS origin or a loopback HTTP origin.")
    token = os.environ.get("MEDHA_DEMO_SESSION", "")
    if not token or any(ord(char) <= 32 or ord(char) > 126 or char == ";" for char in token):
        raise ValueError("Set MEDHA_DEMO_SESSION to the signed-in owner's session value.")
    opener = build_opener(NoRedirect)
    base = f"{origin.scheme}://{origin.netloc}/api/projects/{args.project}/factory"

    def request(path: str, body: dict | None = None, *, raw: bool = False):
        query = Request(base + path, headers={"Cookie": "medha_session=" + token, "Content-Type": "application/json"},
                        data=None if body is None else json.dumps(body).encode())
        with opener.open(query, timeout=30) as response:
            if raw:
                return response.read()
            return json.load(response)

    if args.run:
        ident = str(args.run)
    else:
        state = request("", {"description": args.description, "platforms": ["web"],
                             "max_parallel": args.max_parallel, "token_budget": args.token_budget,
                             "web_runtime": args.web_runtime, **({"model": args.model} if args.model else {})})
        ident = str(UUID(state["id"]))
    path = "/" + ident
    print(f"Run {ident} in project {args.project}", flush=True)
    deadline = time.monotonic() + args.timeout
    last_status = None
    while time.monotonic() < deadline:
        state = request(path)
        status = state["status"]
        if status != last_status:
            complete = sum(task["status"] == "completed" for task in state.get("tasks", []))
            print(f"{status} — {complete}/{len(state.get('tasks', []))} tasks complete", flush=True)
            last_status = status
        if status == "awaiting_approval":
            if not args.approve_plan:
                print(f"Review the plan in App Developer. Resume with --run {ident} --approve-plan after review.")
                return 0
            request(path + "/control", {"action": "approve"})
            args.approve_plan = False
        elif status == "completed":
            if args.output:
                data = request(path + "/builds/web", raw=True)
                with args.output.open("xb") as handle:
                    handle.write(data)
                print(f"Saved {args.output} ({len(data)} bytes).")
            return 0
        elif status in {"failed", "blocked", "cancelled"}:
            print(f"Review run {ident} in App Developer for evidence and recovery options.")
            return 1
        time.sleep(2)
    print(f"Monitoring timed out. The run can be reopened with --run {ident}.", file=sys.stderr)
    return 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--origin", required=True)
    parser.add_argument("--project", type=UUID, required=True)
    parser.add_argument("--run", type=UUID)
    parser.add_argument("--description", default=EXAMPLE)
    parser.add_argument("--model", help="An authorized gateway profile ID.")
    parser.add_argument("--web-runtime", choices=("auto", "typescript"), default="auto")
    parser.add_argument("--approve-plan", action="store_true")
    parser.add_argument("--output", type=Path, help="Exclusive new path for the verified web ZIP.")
    parser.add_argument("--max-parallel", type=int, choices=range(1, 9), default=3)
    parser.add_argument("--token-budget", type=int, default=100_000)
    parser.add_argument("--timeout", type=int, default=1800)
    try:
        return run(parser.parse_args())
    except HTTPError as exc:
        print(f"Nivaru returned HTTP {exc.code}.", file=sys.stderr)
    except (URLError, TimeoutError):
        print("Nivaru could not be reached.", file=sys.stderr)
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
