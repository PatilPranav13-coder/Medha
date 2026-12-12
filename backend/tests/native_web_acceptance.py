"""Explicit trained-checkpoint gate. Run with pytest after training in the CPU workflow."""

import asyncio
import json
import os
from pathlib import Path

import pytest

from app.db import SessionLocal
from app.factory import engine
from app.factory.models import FactoryRun
from app.factory.preflight import BRIEF
from app.factory.web_proposal import WebPlanner
from medha_local_llm.web_requirements import WebRequirements

CASES = [
    (
        "tourism",
        "Build a professional tourism website with responsive pages, search, filtering, "
        "an interactive interface and a backend API.",
        ["search", "filters", "responsive", "api"],
    ),
    ("tasks", BRIEF, ["accounts", "storage", "dashboard", "projects", "tasks", "editing"]),
]


@pytest.mark.parametrize("case,brief,expected", CASES)
def test_native_planner_stops_for_approval(signed_in, case, brief, expected):
    root = Path(os.environ["MEDHA_WEB_PLANNER_DIR"])
    report = json.loads((root / "report.json").read_text())
    model = WebRequirements.load(root / "web-requirements.pt", report["checkpoint_sha256"])
    planner = WebPlanner(model)
    project = signed_in.post("/api/projects", json={"name": "Offline planner trial"}).json()["id"]
    owner = signed_in.get("/api/auth/me").json()["id"]
    with SessionLocal() as db:
        rid = engine.create_run(db, project, owner, brief, ["web"], 2, 5000, web_runtime="typescript").id

    async def forbidden(_):
        pytest.fail("No specialist or verifier may run before owner approval.")

    assert asyncio.run(engine.run_once(SessionLocal, planner, forbidden, forbidden))
    assert not asyncio.run(engine.run_once(SessionLocal, planner, forbidden, forbidden))
    with SessionLocal() as db:
        run = db.get(FactoryRun, rid)
        assert run.status == "awaiting_approval", run.error
        assert run.plan["prd"] == brief
        assert run.plan["features"] == expected
        assert run.files == {} and run.verification == {}
        assert run.tokens_used == 17 and run.reserved_tokens == 0
        tasks = engine.tasks_for(db, run)
        assert all(t.status == "pending" and not t.attempts for t in tasks)
        roles = {t.spec["role"] for t in tasks}
        assert roles == {"backend", "frontend", "qa", "security"} | ({"database"} if case == "tasks" else set())
        record = {
            "version": 1,
            "case": case,
            "status": run.status,
            "checkpoint_sha256": model.digest,
            "features": run.plan["features"],
            "tasks": run.plan["tasks"],
            "tokens": run.tokens_used,
            "files_generated": len(run.files),
            "build_verified": False,
        }
        (root / (case + ".json")).write_text(json.dumps(record, indent=2) + "\n")
