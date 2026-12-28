"""Exercise independent Free accounts on the workspace's real streaming chat route.

With no target this starts a temporary single-worker API, database and loopback
model. For operator-owned staging, supply an HTTPS API and a private JSON array
of {"email", "password"} records for dedicated Free accounts. Point that API's
OpenAI-compatible gateway at the stub served by --serve-stub and select the
model medha-load-stub. Account creation/login is outside the timed burst.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from http.client import HTTPException
from http.cookiejar import CookieJar
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPCookieProcessor, HTTPRedirectHandler, OpenerDirector, ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
MODEL = "medha-load-stub"
MAX_BODY = 256 * 1024
WAIT_SECONDS = 120
CI_DATABASE = "postgresql+psycopg2://medha_ci:local-ci-only@127.0.0.1:5432/medha_capacity_ci"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args: Any) -> None:
        # A staging login must never follow a redirect carrying credentials elsewhere.
        return None


def http_client() -> OpenerDirector:
    return build_opener(ProxyHandler({}), NoRedirect(), HTTPCookieProcessor(CookieJar()))


def request(url: str, body: dict | None = None) -> Request:
    return Request(url, data=json.dumps(body).encode() if body is not None else None,
                   headers={"Content-Type": "application/json", "User-Agent": "NivaruCapacityCheck/1.0"})


def api(client: OpenerDirector, url: str, body: dict | None = None, expected_status: int = 200) -> Any:
    with client.open(request(url, body), timeout=WAIT_SECONDS) as response:
        if response.status != expected_status:
            raise ValueError("Unexpected API status")
        raw = response.read(MAX_BODY + 1)
    if len(raw) > MAX_BODY:
        raise ValueError("API response exceeds size limit")
    return json.loads(raw)


class StubServer(ThreadingHTTPServer):
    request_queue_size = 128
    daemon_threads = True

    def __init__(self, port: int, delay: float):
        super().__init__(("127.0.0.1", port), StubHandler)
        self.delay = delay
        self.lock = threading.Lock()
        self.active = self.peak = self.calls = 0

    @contextmanager
    def generation(self) -> Iterator[None]:
        with self.lock:
            self.calls += 1
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            yield
        finally:
            with self.lock:
                self.active -= 1


class StubHandler(BaseHTTPRequestHandler):
    server: StubServer

    def log_message(self, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"data": [{"id": MODEL}]}).encode())

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BODY:
                raise ValueError
            data = json.loads(self.rfile.read(size))
            message = data["messages"][-1]["content"]
            match = re.fullmatch(r"Check fixture ([a-f0-9]{16})\.", message)
            if data["model"] != MODEL or data["stream"] is not True or (not match and message != "Reply OK."):
                raise ValueError
        except (ValueError, TypeError, KeyError, IndexError):
            self.send_error(400)
            return
        with self.server.generation():
            time.sleep(self.server.delay)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for token in (("Fixture ", match[1] + ".") if match else ("OK.",)):
                chunk = json.dumps({"choices": [{"delta": {"content": token}}]})
                self.wfile.write(f"data: {chunk}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")


@contextmanager
def local_app(users: int, overload: bool, postgres: bool) -> Iterator[tuple[str, StubServer]]:
    if postgres and os.getenv("GITHUB_ACTIONS") != "true":
        raise ValueError("--ci-postgres requires the dedicated GitHub Actions database")
    with tempfile.TemporaryDirectory(prefix="medha-load-") as tmp, StubServer(0, 1.5 if overload else .035) as stub:
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        root = Path(tmp)
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT / "backend"), str(ROOT))), MEDHA_ENV="development",
                   MEDHA_AUTH_SECRET=secrets.token_urlsafe(48), MEDHA_STORAGE_DIR=tmp,
                   MEDHA_DATABASE_URL=CI_DATABASE if postgres else f"sqlite:///{root.as_posix()}/test.db",
                   MEDHA_COOKIE_SECURE="false", MEDHA_REGISTRATION_ENABLED="true", MEDHA_MAX_USERS=str(max(100, users)),
                   MEDHA_AUTH_REQUESTS_PER_IP_PER_MINUTE=str(users + 2), MEDHA_CHAT_REQUESTS_PER_IP_PER_MINUTE=str(users + 2),
                   MEDHA_MAX_CONCURRENT_GENERATIONS="1", MEDHA_MAX_QUEUED_GENERATIONS=str(1 if overload else users),
                   MEDHA_GENERATION_QUEUE_SECONDS=str(WAIT_SECONDS), MEDHA_AI_PROVIDER="openai-compatible",
                   MEDHA_AI_BASE_URL=f"http://127.0.0.1:{stub.server_port}", MEDHA_MODEL_NAME=MODEL,
                   MEDHA_MODELS=MODEL, MEDHA_AI_API_KEY="", MEDHA_REQUIRE_CHAT="false", MEDHA_EMBEDDING_MODEL="",
                   MEDHA_OPENALEX_ENABLED="false", NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
        base = f"http://127.0.0.1:{port}"
        subprocess.run([sys.executable, "-m", "alembic", "-c", "backend/alembic.ini", "upgrade", "head"],
                       cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       check=True, timeout=90)
        proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
                                 "--port", str(port), "--no-access-log"], cwd=ROOT, env=env,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        threading.Thread(target=stub.serve_forever, daemon=True).start()
        try:
            until = time.monotonic() + 60
            while time.monotonic() < until:
                if proc.poll() is not None:
                    raise RuntimeError("Disposable workspace API failed at startup")
                try:
                    if api(http_client(), base + "/readyz")["status"] == "ready":
                        break
                except (URLError, OSError):
                    time.sleep(.1)
            else:
                raise RuntimeError("Disposable workspace API did not become ready")
            yield base, stub
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            stub.shutdown()


@dataclass
class Actor:
    client: OpenerDirector
    path: str
    marker: str


def prepare(base: str, users: int, accounts: list[dict] | None) -> list[Actor]:
    actors = []
    ids: set[str] = set()
    paths: set[str] = set()
    notice = api(http_client(), base + "/api/auth/consent-notice") if accounts is None else {}
    for i in range(users):
        client = http_client()
        marker = secrets.token_hex(8)
        if accounts is None:
            account = api(client, base + "/api/auth/register", {
                "email": f"capacity-{marker}@example.org", "password": secrets.token_urlsafe(32),
                "consent": True, "consent_version": notice["version"]}, expected_status=201)
        else:
            account = api(client, base + "/api/auth/login", accounts[i])
        identity = api(client, base + "/api/auth/me")
        if account["id"] in ids or identity["id"] != account["id"] or identity["plan"] != "free":
            raise ValueError("Expected one independently authenticated Free account per client")
        if api(client, base + "/api/workspaces")["workspaces"] != []:
            raise ValueError("Expected isolated personal accounts without workspace memberships")
        ids.add(account["id"])
        conversation = api(client, base + "/api/conversations", {"mode": "code", "model_name": MODEL}, expected_status=201)
        path = base + f"/api/conversations/{conversation['id']}/messages"
        if path in paths:
            raise ValueError("Expected one distinct conversation per client")
        paths.add(path)
        actors.append(Actor(client, path, marker))
    return actors


@dataclass
class Sample:
    status: int = 0
    outcome: str = "transport_error"
    elapsed: float = 0
    first_token: float | None = None
    retry_after: str | None = None


def send(actor: Actor, barrier: threading.Barrier | None = None) -> Sample:
    prompt = f"Check fixture {actor.marker}."
    expected = f"Fixture {actor.marker}."
    if barrier is not None:
        barrier.wait(timeout=30)
    begun = time.perf_counter()
    result = Sample()
    try:
        with actor.client.open(request(actor.path, {"content": prompt, "web_search": False}), timeout=WAIT_SECONDS + 15) as response:
            result.status = response.status
            if response.headers.get_content_type() != "text/event-stream":
                raise ValueError("SSE expected")
            parts = []
            size = 0
            saved_id = None
            for line in response:
                size += len(line)
                if size > MAX_BODY:
                    raise ValueError("Stream exceeded size limit")
                if not line.startswith(b"data: "):
                    continue
                event = json.loads(line[6:])
                if saved_id or "error" in event:
                    raise ValueError("Unexpected SSE event")
                if event.get("delta"):
                    if result.first_token is None:
                        result.first_token = time.perf_counter() - begun
                    parts.append(event["delta"])
                if event.get("done") and event.get("model") == MODEL:
                    saved_id = event["message_id"]
        result.elapsed = time.perf_counter() - begun
        if not saved_id or "".join(parts) != expected:
            raise ValueError("Incorrect streamed answer")
        rows = api(actor.client, actor.path)
        if (len(rows) == 2 and rows[0]["role"] == "user" and rows[0]["content"] == prompt
                and rows[1]["id"] == saved_id and rows[1]["role"] == "assistant" and rows[1]["content"] == expected):
            result.outcome = "saved"
        else:
            result.outcome = "history_mismatch"
    except HTTPError as exc:
        with exc:
            if result.status == 0:
                result.status = exc.code
                result.retry_after = exc.headers.get("Retry-After")
                result.outcome = f"http_{exc.code}"
            else:
                result.outcome = "history_read_failure"
    except (ValueError, KeyError, TypeError, IndexError):
        result.outcome = "invalid_response"
    except (OSError, HTTPException):
        result.outcome = "transport_error"
    if not result.elapsed:
        result.elapsed = time.perf_counter() - begun
    return result


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    return round(sorted(values)[math.ceil(len(values) * fraction) - 1], 3)


def measure(base: str, users: int, overload: bool, accounts: list[dict] | None, stub: StubServer | None) -> dict:
    actors = prepare(base, users, accounts)
    barrier = threading.Barrier(users)
    with ThreadPoolExecutor(max_workers=users) as pool:
        samples = list(pool.map(lambda actor: send(actor, barrier), actors))
    counts = Counter(s.outcome for s in samples)
    successes = [s for s in samples if s.outcome == "saved"]
    times = [s.elapsed for s in successes]
    ttft = [s.first_token for s in successes if s.first_token is not None]
    rejected = [actor for actor, s in zip(actors, samples) if s.status == 503]
    retries = Counter(s.retry_after or "missing" for s in samples if s.status == 503)
    error_rate = 1 - len(successes) / users
    report = {"scenario": "overload" if overload else "burst", "clients": users,
              "new_free_registrations": users if accounts is None else 0, "authenticated_free_accounts": users,
              "http_statuses": dict(Counter(s.status for s in samples)), "outcomes": dict(counts),
              "verified_saved": len(successes), "error_rate": round(error_rate, 6), "retry_after_seconds": dict(retries),
              "saved_response_seconds_p50": percentile(times, .5), "saved_response_seconds_p95": percentile(times, .95),
              "saved_first_token_seconds_p50": percentile(ttft, .5), "saved_first_token_seconds_p95": percentile(ttft, .95)}
    if stub:
        report.update(stub_calls=stub.calls, stub_peak_active=stub.peak, configured_active=1,
                      configured_waiting=1 if overload else users, queue_timeout_seconds=WAIT_SECONDS,
                      requests_per_ip_per_minute=users + 2)
    passed = error_rate < .01
    if overload:
        try:
            clean = all(api(actor.client, actor.path) == [] for actor in rejected)
        except (OSError, HTTPException, ValueError):
            clean = False
        recovered = bool(rejected) and send(rejected[0]).outcome == "saved"
        passed = (bool(successes) and bool(rejected) and len(successes) + len(rejected) == users
                  and clean and recovered and all(k.isdecimal() and int(k) > 0 for k in retries))
        report.update(rejected_histories_empty=clean, recovery_saved=recovered)
    if stub:
        passed = passed and report["stub_peak_active"] == 1 and report["stub_calls"] == len(successes)
    report["passed"] = passed
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=int, default=50)
    parser.add_argument("--scenario", choices=["burst", "overload"], default="burst")
    parser.add_argument("--out", type=Path, help="Optional counts-only JSON report")
    parser.add_argument("--ci-postgres", action="store_true", help="Use the isolated GitHub Actions medha_capacity_ci database")
    parser.add_argument("--base-url", help="Operator-owned staging API origin (HTTPS)")
    parser.add_argument("--accounts", type=Path, help="Private staging credentials JSON, one test account per client")
    parser.add_argument("--serve-stub", type=int, metavar="PORT", help="Serve only the deterministic model on loopback")
    args = parser.parse_args()
    if args.serve_stub is not None:
        if not 1 <= args.serve_stub <= 65535:
            parser.error("Choose a TCP port between 1 and 65535")
        with StubServer(args.serve_stub, 1.5 if args.scenario == "overload" else .035) as server:
            server.serve_forever()
        return 0
    overload = args.scenario == "overload"
    if not (3 if overload else 1) <= args.users <= 100:
        parser.error("Use 1–100 users for a burst or 3–100 for overload")
    if bool(args.base_url) != bool(args.accounts) or (args.ci_postgres and args.base_url):
        parser.error("Pass --base-url and --accounts together for external staging only")
    try:
        if args.base_url:
            url = urlsplit(args.base_url)
            if url.scheme != "https" or not url.hostname or url.username or url.password or url.path.strip("/") or url.query or url.fragment:
                parser.error("Supply the operator-owned HTTPS staging origin")
            accounts = json.loads(args.accounts.read_text(encoding="utf-8"))
            if not isinstance(accounts, list) or len(accounts) != args.users or not all(
                isinstance(x, dict) and set(x) == {"email", "password"} and all(isinstance(v, str) and v for v in x.values())
                for x in accounts
            ):
                parser.error("Supply one email/password object for each staging test account")
            report = measure(args.base_url.rstrip("/"), args.users, overload, accounts, None)
            report["environment"] = "operator-staging"
        else:
            with local_app(args.users, overload, args.ci_postgres) as (base, stub):
                report = measure(base, args.users, overload, None, stub)
            report["environment"] = "ci-postgresql" if args.ci_postgres else "local-sqlite"
    except (OSError, HTTPException, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        # Error bodies and URLs may refer to accounts; report the failure class and HTTP status only.
        report = {"passed": False, "error": type(exc).__name__, "http_status": getattr(exc, "code", None),
                  "requested_users": args.users, "environment": "operator-staging" if args.base_url else "isolated"}
    output = json.dumps(report, indent=2)
    print(output)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
