"""Test A. A trained planner proposes the work, reviewed fixtures supply the patches."""
import asyncio
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import pytest

from app.db import SessionLocal
from app.factory import engine, model_io, specialists, verification
from app.factory.web_proposal import WebPlanner
from .test_factory_demo import DOCKER_REQUIRED, FIXTURES, factory_api as factory_api

BRIEF = ("Build a professional tourism website with responsive pages, search, filtering, "
         "an interactive interface and a backend API.")
FEATURES = ["search", "filters", "responsive", "api"]
ROOT = FIXTURES / "tourism"


class FixtureTagger:
    """Exercise the owner path without PyTorch on a standard API test runner."""
    digest = "fixture"

    def predict(self, text, budget):
        assert text == BRIEF and budget >= 17
        return FEATURES, 17


def test_tourism_website(factory_api, monkeypatch):
    client, base = factory_api
    directory = os.environ.get("MEDHA_WEB_PLANNER_DIR")
    if directory:
        from medha_local_llm.web_requirements import WebRequirements
        root = Path(directory)
        digest = json.loads((root / "report.json").read_text())["checkpoint_sha256"]
        tagger = WebRequirements.load(root / "web-requirements.pt", digest)
    elif DOCKER_REQUIRED:
        pytest.fail("The strict website gate requires a trained planner checkpoint.")
    else:
        tagger = FixtureTagger()
    planner = WebPlanner(tagger)
    calls = Counter()

    async def recorded(payload, messages, task_type):
        task = payload["task"]
        calls[task["role"]] += 1
        files = {}
        for path in task["paths"]:
            files[path] = "" if path == "tests/__init__.py" else (ROOT / (Path(path).name + ".txt")).read_text()
        return {"files": files, "summary": task["description"], "issues": []}, {
            "tokens": 20, "profile_id": "tourism-fixture"}

    monkeypatch.setattr(model_io, "complete_json", recorded)

    def advance():
        return asyncio.run(engine.run_once(SessionLocal, planner, specialists.execute, verification.verify))

    response = client.post(base, json={"description": BRIEF, "web_runtime": "typescript", "platforms": ["web"],
                                       "max_parallel": 2, "token_budget": 100_000})
    assert response.status_code == 201
    path = base + "/" + response.json()["id"]
    assert advance() and not advance()
    proposed = client.get(path).json()
    assert proposed["status"] == "awaiting_approval" and proposed["plan"]["features"] == FEATURES
    assert not calls and not proposed["files"] and client.get(path + "/builds/web").status_code == 404
    assert client.post(path + "/control", json={"action": "approve"}).status_code == 200
    for _ in range(10):
        if not advance():
            break
    state = client.get(path).json()
    assert calls == {"backend": 1, "frontend": 1, "qa": 1, "security": 1}
    source = client.get(path + "/source")
    assert source.status_code == 200
    build = client.get(path + "/builds/web")
    if not DOCKER_REQUIRED:
        assert state["status"] == "blocked" and build.status_code == 404
        assert state["verification"]["builds"][0]["status"] == "unavailable"
        return
    assert state["status"] == "completed" and state["verification"]["passed"], state["build_history"]
    assert build.status_code == 200
    receipt, = state["verification"]["builds"]
    assert hashlib.sha256(source.content).hexdigest() == receipt["source_sha256"]
    assert hashlib.sha256(build.content).hexdigest() == receipt["sha256"]
    assert client.get(path + "/builds/web", params={"attempt_id": receipt["attempt_id"]}).content == build.content
    evidence = {
        "benchmark_version": 1, "case": "A", "request": BRIEF, "features": FEATURES,
        "planner": "native web requirements", "planner_sha256": tagger.digest,
        "specialists": "recorded responses", "specialist_calls": dict(calls),
        "execution": "isolated Docker", "verification": state["verification"],
        "source_sha256": receipt["source_sha256"], "build_sha256": receipt["sha256"],
    }
    if destination := os.environ.get("MEDHA_FACTORY_DEMO_OUT"):
        target = Path(destination) / "tourism"
        target.mkdir(parents=True, exist_ok=True)
        (target / "source.zip").write_bytes(source.content)
        (target / "web-build.zip").write_bytes(build.content)
        (target / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")


def test_website_browser_is_bound_to_reviewed_bytes_and_read_only_routes():
    from scripts import factory_browser, tourism_browser
    with pytest.raises(ValueError, match="Unreviewed"):
        factory_browser.reviewed_files(b"different source", tourism=True)
    assert tourism_browser.REVIEWED != factory_browser.REVIEWED
    for path in ("/", "/client.js", "/api/places", "/api/unknown"):
        assert tourism_browser.ROUTES.fullmatch(path)
    for path in ("/login", "/tasks/1", "/../", "//outside.invalid", "/api/places?q=other"):
        assert not tourism_browser.ROUTES.fullmatch(path)
