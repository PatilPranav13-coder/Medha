"""Offline planning experiment. Read a short web brief on stdin and preview a validated plan."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
from typing import Protocol

from app.factory import graph, planning


class Tagger(Protocol):
    digest: str

    def predict(self, text: str, budget: int) -> tuple[list[str], int]: ...


# Trusted contracts define file ownership and acceptance checks. Model output
# is limited to choosing features. It cannot supply paths, roles or commands.
CHECKS = {
    "accounts": "Register and sign in, reject invalid credentials and invalidate the session on logout.",
    "storage": "Write a record, reopen SQLite and verify that the record persists.",
    "search": "Search by a substring and check matching and empty results.",
    "filters": "Apply and clear a filter and verify the resulting items.",
    "dashboard": "Check dashboard totals against stored records before and after a change.",
    "projects": "Create two projects, switch between them and verify record separation.",
    "tasks": "Create a task, list it and check its recorded fields.",
    "editing": "Edit an existing record and verify the updated values after a reload.",
    "responsive": "Check navigation and content at both 375px and 1280px widths.",
    "api": "Test valid JSON responses and invalid request handling for the application API.",
}


def proposal(brief: str, features: list[str]) -> dict:
    if not features or set(features) - CHECKS.keys() or len(features) != len(set(features)):
        raise ValueError("A supported, unambiguous set of requirements is required.")
    tasks = []

    def assign(role: str, description: str, paths: list[str], dependencies: list[str], acceptance: list[str]) -> None:
        tasks.append(
            {
                "id": role,
                "role": role,
                "description": description,
                "paths": paths,
                "dependencies": dependencies,
                "acceptance": acceptance,
                "priority": 5,
            }
        )

    persistent = bool(set(features) & {"accounts", "storage", "projects", "tasks", "editing"})
    if persistent:
        assign(
            "database",
            "Implement scoped, transactional SQLite storage.",
            ["store.py"],
            [],
            ["Open a fresh database and check constraints and persistence across connections."],
        )
    server_checks = [CHECKS[k] for k in features if k not in {"dashboard", "responsive"}]
    assign(
        "backend",
        "Serve the page and compiled asset and implement the requested API.",
        ["server.py"],
        ["database"] if persistent else [],
        ["GET /api/health returns HTTP 200 with ok true.", *server_checks],
    )
    assign(
        "frontend",
        "Build accessible pages for the requested features against the server routes.",
        ["index.html", "client.ts"],
        ["backend"],
        [
            "Load the compiled client and exercise navigation.",
            *(CHECKS[k] for k in features if k not in {"api", "storage"}),
        ],
    )
    writers = [t["id"] for t in tasks]
    assign(
        "qa",
        "Exercise the original brief, including any behavior omitted by the feature tagger.",
        ["tests/__init__.py", "tests/test_web.py", "tests/client.test.mjs"],
        writers,
        [CHECKS[k] for k in features],
    )
    assign(
        "security",
        "Independently review data access, untrusted input and the HTTP endpoints.",
        [],
        writers,
        ["Report any unauthorized access or unsafe input handling with file locations."],
    )
    value = {
        "prd": brief,
        "features": features,
        "tasks": tasks,
        "architecture": "Python server.py on port 8080 serves index.html, /client.js and JSON under /api/. "
        "The TypeScript module exports testable logic and guards browser initialization.",
        "stack": ["TypeScript", "Python"] + (["SQLite"] if persistent else []),
        "questions": ["Check the proposed features, omissions and storage assumptions against the full request."],
    }
    validated = planning.validate_plan(value, ["web"], "typescript")
    checked, _ = graph.validate_plan(validated)
    return checked


class WebPlanner:
    """Planner callback for isolated evaluations. Never substitutes for a selected gateway model."""

    def __init__(self, tagger: Tagger):
        self.tagger = tagger

    async def __call__(self, payload: dict) -> dict:
        if (
            payload["platforms"] != ["web"]
            or payload["web_runtime"] != "typescript"
            or payload["revision"] != 1
            or payload.get("model")
            or payload.get("feedback")
            or payload.get("previous_plan")
            or payload.get("previous_verification")
        ):
            raise ValueError("Only new, unassigned TypeScript web briefs are supported.")
        budget = min(payload[k] for k in ("max_call_tokens", "remaining_tokens", "token_budget"))
        tags, count = self.tagger.predict(payload["description"], budget)
        return {
            **proposal(payload["description"], tags),
            "usage": {"tokens": count, "profile_id": "web-requirements-" + self.tagger.digest},
        }


def main() -> None:
    from medha_local_llm.web_requirements import WebRequirements

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    model = WebRequirements.load(args.checkpoint, args.sha256)
    result = asyncio.run(
        WebPlanner(model)(
            {
                "description": sys.stdin.read(2049),
                "platforms": ["web"],
                "web_runtime": "typescript",
                "revision": 1,
                "max_call_tokens": 96,
                "remaining_tokens": 96,
                "token_budget": 96,
            }
        )
    )
    result.pop("prd")  # Never echo the input brief into terminal logs.
    print(json.dumps({"status": "preview_only", "plan": result}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit("Preview unavailable. Check the pinned model and supported web brief.") from error
