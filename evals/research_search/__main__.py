"""Run the opt-in live study with a disposable local app or a signed-in staging account."""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import os
import secrets
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import httpx

from .bank import QUESTIONS, TRANSFER, Question
from .score import Result, check_failures, markdown, score, summarize


ROOT = Path(__file__).resolve().parents[2]


def staging_url(value: str) -> str:
    url = urlsplit(value)
    host = url.hostname or ""
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host == "localhost"
    if (not host or url.username is not None or url.password is not None or url.query or url.fragment
            or url.path not in {"", "/"} or not (url.scheme == "https" or (loopback and url.scheme == "http"))):
        raise argparse.ArgumentTypeError("Use an HTTPS origin, or HTTP on loopback.")
    return value.rstrip("/")


@contextmanager
def local_account() -> Iterator[httpx.Client]:
    # This command runs in its own process. Install the disposable settings before
    # importing FastAPI or Alembic so no existing database or inference service is used.
    if "app.core.config" in sys.modules:
        raise RuntimeError("Run the local study in a fresh interpreter.")
    with TemporaryDirectory(prefix="medha-search-study-") as folder:
        scratch = Path(folder)
        os.environ.update({
            "PYTHON_DOTENV_DISABLED": "1", "MEDHA_ENV": "development",
            "MEDHA_DATABASE_URL": "sqlite:///" + (scratch / "study.db").as_posix(),
            "MEDHA_STORAGE_DIR": str(scratch / "files"), "MEDHA_AUTH_SECRET": secrets.token_urlsafe(48),
            "MEDHA_AI_PROVIDER": "ollama", "MEDHA_AI_BASE_URL": "", "MEDHA_AI_API_KEY": "",
            "MEDHA_MODEL_NAME": "", "MEDHA_MODELS": "", "MEDHA_REQUIRE_CHAT": "false",
            "MEDHA_RESEARCH_SYNTHESIS": "false", "MEDHA_EMBEDDING_MODEL": "", "MEDHA_COOKIE_SECURE": "false",
            "MEDHA_OPENALEX_ENABLED": "false", "MEDHA_OPENALEX_API_KEY": "", "MEDHA_SEMANTIC_SCHOLAR_API_KEY": "",
            "BRAVE_API_KEY": "", "MEDHA_SEARXNG_URL": "", "MEDHA_SEARCH_PROVIDER": "wikipedia",
            "MEDHA_REGISTRATION_ENABLED": "true", "MEDHA_MAX_USERS": "2",
        })
        sys.path.insert(0, str(ROOT / "backend"))
        from alembic import command
        from alembic.config import Config
        from fastapi.testclient import TestClient
        from app.db import engine
        from app.main import app

        try:
            command.upgrade(Config(str(ROOT / "backend/alembic.ini")), "head")
            with TestClient(app) as client:
                notice = client.get("/api/auth/consent-notice").raise_for_status().json()
                client.post("/api/auth/register", json={
                    "email": "research-study@example.org", "password": secrets.token_urlsafe(32),
                    "consent": True, "consent_version": notice["version"],
                }).raise_for_status()
                yield client
        finally:
            engine.dispose()


@contextmanager
def staging_account(origin: str) -> Iterator[httpx.Client]:
    email, password = os.environ.get("MEDHA_EVAL_EMAIL"), os.environ.get("MEDHA_EVAL_PASSWORD")
    if not email or not password:
        raise ValueError("Provide the dedicated staging account in MEDHA_EVAL_EMAIL and MEDHA_EVAL_PASSWORD.")
    with httpx.Client(base_url=staging_url(origin), follow_redirects=False, trust_env=False, timeout=25) as client:
        client.post("/api/auth/login", json={"email": email, "password": password}).raise_for_status()
        try:
            yield client
        finally:
            client.post("/api/auth/logout")


def measure(client: httpx.Client, item: Question) -> Result:
    row = Result(item.id, item.domain, item.kind)
    started = None
    try:
        conversation = client.post("/api/conversations", json={"mode": "research", "title": "Search evaluation " + item.id})
        path = "/api/conversations/" + conversation.raise_for_status().json()["id"] + "/messages"
        started = time.perf_counter()
        response = client.post(path, json={"content": item.prompt, "search_mode": "always"})
        # Keep full precision for the 12-second decision. Round only for display.
        row.seconds = time.perf_counter() - started
        response.raise_for_status()
        if not response.headers.get("content-type", "").startswith("text/event-stream"):
            row.error = "expected_event_stream"
            return row
        events = [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")]
        if (not events or any(not isinstance(event, dict) or "error" in event for event in events)
                or events[-1].get("done") is not True or any(event.get("done") for event in events[:-1])):
            row.error = "incomplete_stream"
            return row
        end = events[-1]
        text = "".join(event.get("delta", "") for event in events)
        history = client.get(path).raise_for_status().json()
        if (len(history) != 2 or history[0]["role"] != "user" or history[0]["content"] != item.prompt
                or history[1]["id"] != end["message_id"] or history[1]["role"] != "assistant"
                or history[1]["content"] != text or history[1]["sources"] != end["sources"]
                or not history[1]["model_provider"] or history[1]["model_provider"] != end["model_provider"]):
            row.error = "stream_history_mismatch"
            return row
        return score(item, history[1], row.seconds)
    except httpx.HTTPStatusError as exc:
        row.error = f"http_{exc.response.status_code}"
    except (httpx.HTTPError, KeyError, ValueError, TypeError) as exc:
        # Never copy service error bodies, account details or source content into a report.
        row.error = type(exc).__name__
    if started is not None and row.seconds is None:
        row.seconds = time.perf_counter() - started
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--local", action="store_true", help="Disposable SQLite app, live keyless public providers")
    where.add_argument("--base-url", type=staging_url, help="Use a dedicated account on this staging origin")
    parser.add_argument("--out", type=Path, required=True, help="Destination for the JSON report")
    parser.add_argument("--panel", choices=("primary", "transfer"), default="primary")
    parser.add_argument("--check", action="store_true", help="Fail on protocol, citation, extract support, abstention or latency errors")
    args = parser.parse_args()
    if args.out.suffix.lower() != ".json":
        parser.error("--out must name a JSON file. Its companion Markdown report uses the same stem.")
    questions = QUESTIONS if args.panel == "primary" else TRANSFER
    rows = []
    with (local_account() if args.local else staging_account(args.base_url)) as client:
        for item in questions:
            row = measure(client, item)
            if args.local and not row.error and row.provider != "extractive":
                row.error = "unexpected_local_provider"
            rows.append(row)
            print(f"{item.id}: {row.error or ('cited' if row.valid else 'uncited')}, {row.seconds}s", flush=True)
            # Space catalogue requests even if a staging cache answers immediately.
            if item.kind == "publication":
                time.sleep(3)
    summary = summarize(rows)
    failures = check_failures(summary)
    bank = json.dumps([asdict(q) for q in questions], ensure_ascii=False, sort_keys=True).encode()
    report = {"completed_at": datetime.now(timezone.utc).isoformat(), "bank_sha256": hashlib.sha256(bank).hexdigest(),
              "panel": args.panel,
              "environment": "local ASGI, SQLite, keyless extractive" if args.local else "staging HTTP",
              "summary": summary, "failed_checks": failures, "cases": [asdict(row) for row in rows]}
    if (ROOT / ".git").exists():
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
        report["runner_revision"] = revision.stdout.strip()
        report["local_serving_changes"] = bool(subprocess.run(
            ["git", "diff", "--quiet", "HEAD", "--", "backend/app", "websearch", "safety"], cwd=ROOT
        ).returncode) if args.local else None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.out.with_suffix(".md").write_text(markdown(rows, report["environment"]), encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    if args.check and failures:
        raise SystemExit("Failed search checks: " + ", ".join(failures))


if __name__ == "__main__":
    main()
