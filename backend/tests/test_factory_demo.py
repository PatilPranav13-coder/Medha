"""Task manager acceptance with fixture inference and the production App Factory.

The fixture replaces only the decoded model response. Planning, validation,
parallel dispatch, leases, storage, HTTP routes, archives and (in the hardened
Docker job) tests, startup and build verification use the real implementations.
The application sources are text fixtures so pytest never imports candidate code.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import replace
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.db import SessionLocal
from app.factory import engine, model_io, planning, router, specialists, verification
from app.main import app

FIXTURES = Path(__file__).parent / "fixtures" / "factory_demo"
TASK_MANAGER = ("Build a task management application with user registration, login, task creation, editing, "
                "deletion, due dates, priority labels and a dashboard.")
PROJECT_BOARD = ("Build a task management application with registration, authentication, database persistence, "
                 "project management, task creation, editing and dashboard.")
WEBSITE = "Build a website showing our weekend science club schedule."
DOCKER_REQUIRED = os.environ.get("MEDHA_REQUIRE_AGENT_DOCKER_TESTS") == "1"
MOBILE_OR_DESKTOP = {"android", "ios", "macos", "windows"}


def task(key, role, description, paths=(), dependencies=()):
    return {"id": key, "role": role, "description": description, "paths": list(paths),
            "dependencies": list(dependencies), "acceptance": [description], "priority": 5}


def fixture_plan(description):
    web_only = description == WEBSITE
    if web_only:
        steps = [
            task("site", "web", "Serve a schedule in accessible HTML.", ["dashboard.html", "server.py"]),
            task("test", "qa", "Test page loading and the club schedule.", ["tests/__init__.py", "tests/test_schedule.py"], ["site"]),
            task("review", "security", "Review the integrated static site and its HTTP surface.", dependencies=["site"]),
        ]
        features = ["Schedule website"]
    else:
        steps = [
            task("data", "database", "Persist users, sessions and owner-scoped CRUD with SQLite.", ["store.py"]),
            task("dashboard", "frontend", "Implement the HTML dashboard, forms and CRUD controls.", ["dashboard.html"]),
            task("api", "backend", "Connect the HTTP server, authentication sessions and task APIs.", ["server.py"], ["data", "dashboard"]),
            task("test", "qa", "Verify complete authenticated journeys and owner boundaries using HTTP.",
                 ["tests/__init__.py", "tests/test_user_journey.py"], ["api", "data", "dashboard"]),
            task("review", "security", "Review all integrated routes, authentication and data isolation.",
                 dependencies=["api", "data", "dashboard"]),
        ]
        features = ["Registration and login", "Task creation, editing and deletion", "Due dates", "Priority labels", "Dashboard"]
        if description == PROJECT_BOARD:
            features += ["Project management", "Persistent project assignments"]
            steps[0]["description"] = "Store per-owner projects and task assignments with SQLite."
            steps[1]["description"] = "Create, rename, filter and remove empty projects on the task dashboard."
            steps[2]["description"] = "Authenticate users and expose owner-scoped task and project APIs."
            steps[3]["description"] = "Test persistence across restart, owner isolation and project assignment."
            for step in steps:
                step["acceptance"] = [step["description"]]
    return {"prd": description, "architecture": "Standard-library Python server.py on port 8080 serving an HTML dashboard.",
            "stack": ["Python standard library", "HTML", "SQLite"], "features": features, "tasks": steps}


class RecordedModel:
    """Deterministic transport used only in this test; record actual call overlap."""
    def __init__(self, fail_first=False):
        self.calls = Counter()
        self.intervals = {}
        self.arrived = set()
        self.rendezvous = None
        self.fail_first = fail_first

    async def complete(self, payload, messages, task_type):
        assert messages and any("content" in message for message in messages)
        usage = {"tokens": 20, "input_tokens": 10, "output_tokens": 10, "profile_id": "fixture-model"}
        step = payload.get("task")
        if not step:
            self.calls["planner"] += 1
            return fixture_plan(payload["description"]), usage
        key = step["id"]
        self.calls[key] += 1
        start = monotonic()
        if key in {"data", "dashboard"}:
            if self.rendezvous is None:
                self.rendezvous = asyncio.Event()
            self.arrived.add(key)
            if self.arrived == {"data", "dashboard"}:
                self.rendezvous.set()
            await asyncio.wait_for(self.rendezvous.wait(), timeout=8)
            await asyncio.sleep(0)
        if self.fail_first and key == "api" and self.calls[key] == 1:
            raise RuntimeError("fixture transient model failure")
        sources = {}
        for name in step["paths"]:
            if name == "tests/__init__.py":
                sources[name] = '"""Tests for the task board."""\n'
            else:
                folder = FIXTURES / "club" if payload["description"] == WEBSITE else FIXTURES
                sources[name] = (folder / (Path(name).name + ".txt")).read_text(encoding="utf-8")
        self.intervals[key] = (start, monotonic())
        return {"files": sources, "summary": step["description"], "issues": []}, usage


@pytest.fixture
def factory_api(monkeypatch, signed_in):
    monkeypatch.setattr(router, "settings", replace(router.settings, agent_enabled=True))
    monkeypatch.setattr(verification, "settings", replace(verification.settings, sandbox_enabled=DOCKER_REQUIRED))
    for setting in ("MEDHA_FACTORY_WEB_BUILD_URL", "MEDHA_FACTORY_WEB_BUILD_TOKEN"):
        monkeypatch.delenv(setting, raising=False)
    project = signed_in.post("/api/projects", json={"name": "Factory acceptance"})
    assert project.status_code == 201, project.text
    return signed_in, "/api/projects/" + project.json()["id"] + "/factory"


def submit(client, path, description):
    response = client.post(path, json={"description": description, "platforms": ["web"],
                                       "max_parallel": 3, "token_budget": 100_000})
    assert response.status_code == 201, response.text
    return path + "/" + response.json()["id"]


def wave(session_factory):
    return asyncio.run(engine.run_once(session_factory, planning.plan, specialists.execute, verification.verify))


def retain_verified_demo(slug, state, source, build, model):
    """Keep real, verified CI outputs for the owner to download after the job."""
    destination = os.environ.get("MEDHA_FACTORY_DEMO_OUT")
    if not destination or not DOCKER_REQUIRED:
        return
    assert state["status"] == "completed" and state["verification"]["passed"]
    target = Path(destination) / slug
    target.mkdir(exist_ok=True, parents=True)
    (target / "source.zip").write_bytes(source)
    (target / "web-build.zip").write_bytes(build)
    intervals = model.intervals
    parallel_pairs = [
        [left, right] for left, a in intervals.items() for right, b in intervals.items()
        if left < right and max(a[0], b[0]) < min(a[1], b[1])
    ]
    evidence = {
        "request": state["description"], "inference": "recorded test adapter", "execution": "isolated Docker",
        "status": state["status"], "platforms": state["platforms"], "overlapping_calls": parallel_pairs,
        "roles": sorted({task["role"] for task in state["tasks"]}), "model_calls_by_task": dict(model.calls),
        "tasks": [{key: t[key] for key in ("id", "role", "dependencies", "status", "attempts", "workspace_id")}
                  for t in state["tasks"]],
        "benchmark_version": 2 if state["description"] == PROJECT_BOARD else 1,
        "cases": {"typescript-task-board": ["B"], "debugging": ["B", "F"]}.get(slug, []),
        "build_history": state.get("build_history", []),
        "verification": state["verification"], "source_sha256": hashlib.sha256(source).hexdigest(),
        "build_sha256": hashlib.sha256(build).hexdigest(),
    }
    (target / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")


def test_task_manager_factory_journey(factory_api, monkeypatch):
    client, path = factory_api
    model = RecordedModel(fail_first=True)
    monkeypatch.setattr(model_io, "complete_json", model.complete)
    run = submit(client, path, TASK_MANAGER)
    assert client.get(run + "/source").status_code == 409
    assert wave(SessionLocal)
    first = client.get(run).json()
    assert first["status"] == "awaiting_approval" and model.calls["planner"] == 1
    assert "Priority labels" in first["plan"]["features"]
    roles = {entry["role"] for entry in first["tasks"]}
    assert {"frontend", "backend", "database", "qa", "security"} <= roles
    assert not MOBILE_OR_DESKTOP & roles
    response = client.post(run + "/control", json={"action": "approve"})
    assert response.status_code == 200, response.text
    assert wave(SessionLocal)
    first_tasks = {entry["id"]: entry for entry in client.get(run).json()["tasks"]}
    data, dashboard = first_tasks["data"], first_tasks["dashboard"]
    assert data["status"] == dashboard["status"] == "completed"
    assert data["workspace_id"] and dashboard["workspace_id"] and data["workspace_id"] != dashboard["workspace_id"]
    data_interval, dashboard_interval = model.intervals["data"], model.intervals["dashboard"]
    assert max(data_interval[0], dashboard_interval[0]) < min(data_interval[1], dashboard_interval[1])

    # Discard worker/connection state, restart the API lifespan and retain the session cookie.
    restarted_engine = create_engine(settings.database_url, connect_args={"check_same_thread": False})
    resumed_sessions = sessionmaker(bind=restarted_engine, expire_on_commit=False)
    try:
        with TestClient(app, cookies=client.cookies) as restarted:
            resumed = restarted.get(run)
            assert resumed.status_code == 200, resumed.text
            assert {t["id"]: t["workspace_id"] for t in resumed.json()["tasks"] if t["status"] == "completed"} == {
                "data": data["workspace_id"], "dashboard": dashboard["workspace_id"]}
            for _ in range(18):
                if not wave(resumed_sessions):
                    break
            final = restarted.get(run).json()
            assert model.calls["planner"] == model.calls["data"] == model.calls["dashboard"] == 1
            assert model.calls["api"] == 2, (model.calls, final["status"])
            assert all(t["status"] == "completed" for t in final["tasks"]), final["tasks"]
            assert any(event["event_type"] == "task_started" for event in final["events"])
            assert any(event["event_type"] == "task_completed" for event in final["events"])
            archive = restarted.get(run + "/source")
            assert archive.status_code == 200
            with ZipFile(BytesIO(archive.content)) as source:
                assert set(source.namelist()) == {"server.py", "store.py", "dashboard.html",
                                                  "tests/__init__.py", "tests/test_user_journey.py"}
                assert source.read("server.py") == (FIXTURES / "server.py.txt").read_bytes()
            build = restarted.get(run + "/builds/web")
            if DOCKER_REQUIRED:
                assert final["status"] == "completed", final["verification"]
                assert final["verification"]["passed"] is True
                checks = {record["name"]: record for record in final["verification"]["checks"]}
                assert checks["HTTP startup"]["observed_http"] == 200
                assert checks["Unit and integration tests"]["counts"]["passed"] >= 4
                record = next(b for b in final["verification"]["builds"] if b["platform"] == "web")
                assert record["status"] == "passed" and record["downloadable"]
                assert build.status_code == 200
                assert hashlib.sha256(build.content).hexdigest() == record["sha256"]
                retain_verified_demo("task-manager", final, archive.content, build.content, model)
            else:
                assert final["status"] != "completed"
                assert final["verification"]["passed"] is False
                assert build.status_code == 404
            assert restarted.get(run + "/builds/ios").status_code == 404
    finally:
        restarted_engine.dispose()


def test_website_only_plans_no_mobile_or_desktop_agents(factory_api, monkeypatch):
    client, path = factory_api
    model = RecordedModel()
    monkeypatch.setattr(model_io, "complete_json", model.complete)
    run = submit(client, path, WEBSITE)
    assert wave(SessionLocal)
    state = client.get(run).json()
    assert state["status"] == "awaiting_approval"
    assert {task["role"] for task in state["tasks"]} == {"web", "qa", "security"}
    assert state["platforms"] == ["web"] and model.calls == {"planner": 1}
    assert client.post(run + "/control", json={"action": "approve"}).status_code == 200
    for _ in range(12):
        if not wave(SessionLocal):
            break
    final = client.get(run).json()
    assert {agent["role"] for agent in final["agents"]}.isdisjoint(MOBILE_OR_DESKTOP)
    assert model.calls["site"] == 1 and model.calls["test"] == 1
    assert "Weekend science club" in final["files"]["dashboard.html"]
    source = client.get(run + "/source")
    build = client.get(run + "/builds/web")
    assert source.status_code == 200
    assert (final["status"] == "completed") == DOCKER_REQUIRED
    assert build.status_code == (200 if DOCKER_REQUIRED else 404)
    if DOCKER_REQUIRED:
        retain_verified_demo("science-club", final, source.content, build.content, model)

class FullStackModel(RecordedModel):
    async def complete(self, payload, messages, task_type):
        answer, usage = await super().complete(payload, messages, task_type)
        if not payload.get("task"):
            answer["stack"].append("TypeScript")
            for spec in answer["tasks"]:
                if spec["id"] == "dashboard":
                    spec["paths"].append("client.ts")
                if spec["id"] == "test":
                    spec["paths"].append("tests/client.test.mjs")
            if payload["revision"] == 2:
                failure = next(item for item in payload["previous_verification"]["checks"]
                               if item["name"] == "TypeScript compilation")
                assert failure["error"]["locations"][0]["code"] == 2322
                assert failure["error"]["owners"] == ["dashboard"]
                assert "declared type" in failure["error"]["hint"]
                answer["repair_tasks"] = ["dashboard"]
        elif payload["task"]["id"] == "dashboard":
            files = answer["files"]
            html = files["dashboard.html"].partition("<script>")[0]
            files["dashboard.html"] = html + '<script type="module" src="/client.js"></script></body></html>'
            if payload["revision"] == 1:
                files["client.ts"] += '\nexport const broken: number = "string";\n'
            else:
                assert "broken" in payload["workspace"]["client.ts"]
                assert payload["feedback"][0]["category"] == "compilation"
        return answer, usage


@pytest.mark.parametrize("recorded_worker", [True, False], ids=["protocol-fixture", "deployment-gate"])
def test_full_stack_repair_and_versioned_download(factory_api, monkeypatch, recorded_worker):
    if recorded_worker:
        from .test_factory_profiles import ProtocolRunner, pins
        pins(monkeypatch)
        monkeypatch.setattr(verification, "settings", replace(verification.settings, sandbox_enabled=True))
        monkeypatch.setattr(verification, "DockerRunner", lambda **kwargs: ProtocolRunner())
    client, path = factory_api
    model = FullStackModel()
    monkeypatch.setattr(model_io, "complete_json", model.complete)
    response = client.post(path, json={"description": PROJECT_BOARD, "web_runtime": "typescript",
                                       "platforms": ["web"], "max_parallel": 3, "token_budget": 100_000})
    assert response.status_code == 201
    run = path + "/" + response.json()["id"]
    assert wave(SessionLocal)
    assert client.post(run + "/control", json={"action": "approve"}).status_code == 200
    for _ in range(12):
        if not wave(SessionLocal):
            break
    first = client.get(run).json()
    assert first["web_runtime"] == "typescript"
    assert "Project management" in first["plan"]["features"]
    assert client.get(run + "/builds/web").status_code == 404
    if not recorded_worker and not DOCKER_REQUIRED:
        assert first["status"] == "blocked" and first["verification"]["builds"][0]["status"] == "unavailable"
        assert model.calls["planner"] == 1
        return
    assert first["status"] == "awaiting_approval", (first["status"], first["error"], first["build_history"])
    failed, = first["build_history"]
    assert not failed["downloadable"]
    old = run + "/attempts/" + failed["attempt_id"] + "/source"
    with ZipFile(BytesIO(client.get(old).content)) as archive:
        assert b"broken" in archive.read("client.ts")
    assert client.get(run + "/builds/web", params={"attempt_id": failed["attempt_id"]}).status_code == 404
    assert client.post(run + "/control", json={"action": "approve"}).status_code == 200
    for _ in range(12):
        if not wave(SessionLocal):
            break
    final = client.get(run).json()
    assert final["status"] == "completed", (final["status"], final["error"], final["build_history"])
    assert final["revision"] == 2 and model.calls["dashboard"] == 2 and model.calls["data"] == 1
    assert len(final["build_history"]) == 2
    assert any(e["event_type"] == "build_stage" for e in final["events"])
    checks = {c["name"]: c for c in final["verification"]["checks"]}
    assert checks["Regression protection"]["status"] == "passed"
    assert checks["Client tests"]["counts"]["passed"] == 2
    assert checks["Unit and integration tests"]["counts"]["passed"] == (4 if recorded_worker else 7)
    assert checks["HTTP startup"]["api_status"] == 200
    artifact, = final["verification"]["builds"]
    assert "outputs" not in artifact and artifact["revision"] == 2
    source = client.get(run + "/source").content
    dist = client.get(run + "/builds/web").content
    assert hashlib.sha256(dist).hexdigest() == artifact["sha256"]
    assert hashlib.sha256(source).hexdigest() == artifact["source_sha256"] != artifact["sha256"]
    with ZipFile(BytesIO(dist)) as archive:
        assert b"broken" not in archive.read("client.ts")
        assert hashlib.sha256(archive.read("client.js")).hexdigest() == checks["HTTP startup"]["asset_sha256"]
        assert "medha.build.json" in archive.namelist()
    if not recorded_worker:
        retain_verified_demo("typescript-task-board", final, source, dist, model)
    assert client.post(run + "/control", json={"action": "revise", "instruction": "Add filters"}).status_code == 200
    assert client.get(run + "/builds/web").status_code == 404
    assert client.get(run + "/builds/web", params={"attempt_id": artifact["attempt_id"]}).content == dist


@pytest.mark.skipif(not DOCKER_REQUIRED, reason="Requires the real isolated TypeScript and Python images.")
def test_repair_two_independent_defects_without_weakening_tests(factory_api, monkeypatch):
    class BrokenAPI(FullStackModel):
        async def complete(self, payload, messages, task_type):
            answer, usage = await super().complete(payload, messages, task_type)
            step = payload.get("task")
            if not step and payload["revision"] == 3:
                checks = payload["previous_verification"]["checks"]
                defect = next(c["error"] for c in checks if c["name"] == "HTTP startup")
                assert defect["category"] == "api" and defect["owners"] == ["api"]
                answer["repair_tasks"] = ["api"]
            if step and step["id"] == "api" and payload["revision"] < 3:
                code = answer["files"]["server.py"]
                answer["files"]["server.py"] = code.replace('{"ok": True}', '{"ok": False}')
            return answer, usage

    client, path = factory_api
    model = BrokenAPI()
    monkeypatch.setattr(model_io, "complete_json", model.complete)
    run = submit(client, path, PROJECT_BOARD)
    for revision in (1, 2, 3):
        for _ in range(12):
            if not wave(SessionLocal):
                break
        state = client.get(run).json()
        assert state["status"] == "awaiting_approval" and state["revision"] == revision, (state["error"], state["build_history"])
        assert client.get(run + "/builds/web").status_code == 404
        assert client.post(run + "/control", json={"action": "approve"}).status_code == 200
    for _ in range(12):
        if not wave(SessionLocal):
            break
    final = client.get(run).json()
    assert final["status"] == "completed" and final["revision"] == 3, final["build_history"]
    first, second, third = final["build_history"]
    assert [r["downloadable"] for r in (first, second, third)] == [False, False, True]
    assert len({r["source_sha256"] for r in (first, second, third)}) == 3
    assert model.calls["planner"] == 3 and model.calls["data"] == 1 and model.calls["dashboard"] == 2
    assert second["checks"][1]["tests_sha256"] == third["checks"][1]["tests_sha256"]
    assert all(c["status"] == "passed" for c in third["checks"])
    assert client.get(run + "/builds/web").status_code == 200
    retain_verified_demo("debugging", final, client.get(run + "/source").content,
                         client.get(run + "/builds/web").content, model)
