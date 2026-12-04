"""Run the literature demonstration in a disposable, offline application workspace."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import tempfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Save the complete JSON review packet (default: stdout)")
    parser.add_argument("--review-sheet", type=Path, help="Write a CSV worksheet for an independent reviewer")
    args = parser.parse_args()
    if args.output and args.review_sheet and args.output.resolve() == args.review_sheet.resolve():
        parser.error("--output and --review-sheet must be different paths")
    with tempfile.TemporaryDirectory(prefix="medha-literature-") as scratch:
        os.environ.update(
            MEDHA_ENV="development",
            MEDHA_DATABASE_URL=f"sqlite:///{scratch}/benchmark.db",
            MEDHA_STORAGE_DIR=f"{scratch}/originals",
            MEDHA_AUTH_SECRET=secrets.token_urlsafe(48),
            MEDHA_COOKIE_SECURE="false",
            MEDHA_REGISTRATION_ENABLED="true",
            MEDHA_EMBEDDING_MODEL="",
            MEDHA_AI_PROVIDER="ollama",
            MEDHA_AI_BASE_URL="",
            MEDHA_NATIVE_CHECKPOINT="",
        )
        # Application settings are read at import time; isolate the database before importing the app.
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))
        from fastapi.testclient import TestClient
        from app.db import engine
        from app.main import app
        from .benchmark import evaluate, write_review_sheet

        if engine.url.database != f"{scratch}/benchmark.db":
            raise RuntimeError("Run the benchmark in a fresh Python process with python -m evals.literature.")

        with TestClient(app) as client:
            client.post(
                "/api/auth/register", json={"email": "review@example.org", "password": secrets.token_urlsafe(24)}
            ).raise_for_status()
            results = evaluate(client)
    if args.review_sheet:
        write_review_sheet(results, args.review_sheet)
    output = json.dumps(results, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
