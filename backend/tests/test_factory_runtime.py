"""Policy and integration tests use offline input. Docker checks are separate."""
from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.db import SessionLocal
from app.factory import engine, planning, node_contract as profiles, router, telemetry, verification
from app.factory.builds import source_digest, source_zip
from app.factory.models import FactoryAttempt, FactoryRun
from app.factory.node_contract import MANAGED, NODE, prepare
from app.factory.profiles.registry import PYTHON
from app.sandbox.runner import validate_command

from . import signup_details
from .test_factory_builds import WEB
from .test_factory_specialists import webplan

WEB_FILES = {"server.ts": "export {};", "index.html": "<title>Example</title>", "tests/page.test.ts": "export {};"}


def test_lock_preserves_reviewed_integrity_and_no_install_hooks():
    files = prepare(WEB_FILES)
    report = profiles.build_manifest(files, source_digest(source_zip(files)))
    root = Path(__file__).resolve().parents[2]
    audited = json.loads((root / "frontend/package-lock.json").read_text(encoding="utf8"))["packages"]
    assert len(report["dependencies"]) == 3
    for dep in report["dependencies"]:
        reference = audited["node_modules/" + dep["name"]]
        assert dep["resolved"].startswith("https://registry.npmjs.org/")
        assert dep["integrity"].startswith("sha512-")
        for field in ("resolved", "integrity", "version"):
            assert dep[field] == reference[field]
    assert set(json.loads(files["package.json"])["scripts"]) == {"build", "test", "start"}
    assert report["network"] == "none" and NODE.limits.timeout_seconds == 45
    assert len(report["files"]) == len(files)
    assert files == prepare(WEB_FILES)
    assert not MANAGED.keys() & WEB_FILES.keys()


@pytest.mark.parametrize("name", [*MANAGED, ".npmrc", "node_modules/package.json", "nested/.npmrc",
                                  "dist/server.js", "npm-shrinkwrap.json", "inner/Package.JSON", "a/yarn.lock"])
def test_model_cannot_own_install_inputs_or_output(name):
    with pytest.raises(ValueError):
        prepare({**WEB_FILES, name: "spoofed"})


@pytest.mark.parametrize("file", [*MANAGED, "sub/.npmrc", "node_modules/unreviewed/index.js"])
def test_tampered_snapshot_never_reaches_execution(file):
    files = prepare(WEB_FILES)
    files[file] = '{"scripts":{"install":"unexpected"},"dependencies":{"other":"latest"}}'
    result = asyncio.run(verification.verify({"files": files, "web_runtime": "node_server", "platforms": ["web"]},
                                              runner=object()))
    assert not result["passed"] and result["checks"][0]["name"] == "Dependency policy"


def test_node_plan_enforces_runtime_and_leaves_room_for_worker_files():
    spec = webplan()
    with pytest.raises(ValueError):
        planning.validate_plan(spec, ["web"], "node_server")
    spec["tasks"][0]["paths"] = ["server.ts"]
    spec["tasks"][2]["paths"] = ["tests/p.test.ts"]
    assert planning.validate_plan(spec, ["web"], "node_server")
    spec["tasks"][0]["paths"].append("package.json")
    with pytest.raises(ValueError):
        planning.validate_plan(spec, ["web"], "node_server")
    with pytest.raises(ValueError):
        profiles.check_node_paths(set(WEB_FILES) | {f"f{n}.ts" for n in range(115)})
    with pytest.raises(ValueError):
        validate_command("node_web", ["browser"])


def test_missing_or_stale_build_evidence_cannot_be_accepted(monkeypatch):
    from .test_factory_node import APP, IMAGE_ID, FakeWorker

    monkeypatch.setenv("MEDHA_NODE_WEB_IMAGE_ID", IMAGE_ID)
    payload = {"files": APP, "web_runtime": "node_server", "platforms": ["web"]}
    receipt = asyncio.run(verification.verify(payload, runner=FakeWorker()))
    build = receipt["builds"][0]
    profiles.verify_receipt(APP, receipt, build, 1, {})
    for check in receipt["checks"]:
        reduced = [row for row in receipt["checks"] if row != check]
        with pytest.raises(ValueError):
            profiles.verify_receipt(APP, {**receipt, "checks": reduced}, build, 1, {})
    for change in ({"source_sha256": "2" * 64}, {"revision": 2}, {"images": {}}, {"provider": "remote"}):
        with pytest.raises(ValueError):
            profiles.verify_receipt(APP, receipt, {**build, **change}, 1, {})


@pytest.fixture
def project(signed_in, monkeypatch):
    monkeypatch.setattr(router, "settings", replace(router.settings, agent_enabled=True))
    pid = signed_in.post("/api/projects", json={"name": "Project owner"}).json()["id"]
    return f"/api/projects/{pid}/factory"


def test_runtime_catalog_uses_builder_heartbeats_and_validates_input(project, signed_in):
    body = {"description": "Make a research website", "platforms": ["web"]}
    for request in ({"web_runtime": "shell"}, {"web_runtime": NODE.name, "platforms": ["ios"]}, {"image": "custom"}):
        assert signed_in.post(project, json={**body, **request}).status_code == 422
    assert signed_in.post(project, json=body).json()["web_runtime"] == "auto"
    assert not signed_in.get(project + "/catalog").json()["workers"]["builder"]["runtimes"]
    with SessionLocal() as db:
        telemetry.record_heartbeat(db, "coordinator", "coordinator", None, [PYTHON.selector])
        telemetry.record_heartbeat(db, "builder", "builder", None, [NODE.selector])
    choices = signed_in.get(project + "/catalog").json()["workers"]["builder"]["runtimes"]
    assert choices == [NODE.selector]


def test_owner_pause_fences_verifier_and_keeps_approval(project, signed_in):
    created = signed_in.post(project, json={"description": "Build a calendar", "platforms": ["web"]}).json()
    rid = created["id"]
    path = project + "/" + rid
    control = path + "/control"

    def send(action):
        return signed_in.post(control, json={"action": action})

    assert send("pause").json()["status"] == "paused"
    assert send("approve").status_code == 409
    assert send("resume").json()["status"] == "queued"
    with SessionLocal() as db:
        row = db.get(FactoryRun, rid)
        row.status, row.files = "verifying", WEB
        db.commit()
    lease = engine._claim(SessionLocal, {"verify"}, 30)
    dispatch, = engine._prepare(SessionLocal, *lease)
    assert send("pause").json()["status"] == "paused"
    assert send("resume").json()["status"] == "verifying"
    assert send("resume").status_code == 409
    engine._finish(SessionLocal, dispatch, {"passed": True}, None, {"tokens": 0})
    view = signed_in.get(path).json()
    assert view["status"] == "verifying" and not view["build_history"]
    assert view["agents"][-1]["status"] == "cancelled"


def test_history_access_and_digest_are_checked(project, signed_in):
    created = signed_in.post(project, json={"description": "Build an application", "platforms": ["web"]}).json()
    rid = created["id"]
    path = project + "/" + rid
    assert signed_in.get(path + "/report").status_code == 409
    digest = hashlib.sha256(source_zip(WEB)).hexdigest()
    with SessionLocal() as db:
        run = db.get(FactoryRun, rid)
        result = {"source_sha256": digest, "passed": False, "builds": []}
        run.files, run.verification = WEB, result
        build = FactoryAttempt(run_id=rid, task_key="__verify", role="verification", revision=1, status="blocked",
                               reserved=0, result={"snapshot": WEB, "receipt": result})
        db.add(build)
        db.flush()
        attempt_id = build.id
        db.commit()
    version = f"{path}/attempts/{attempt_id}"
    assert signed_in.get(version + "/source").content == source_zip(WEB)
    assert signed_in.get(path + "/report").json() == signed_in.get(version + "/report").json() == result
    assert "no-store" in signed_in.get(version + "/report").headers["Cache-Control"]
    outsider = TestClient(signed_in.app)
    assert outsider.post("/api/auth/register", json=signup_details("new@example.org", "private-example")).status_code == 201
    for url in (version + "/source", version + "/report", path + "/report"):
        assert outsider.get(url).status_code == 404
    with SessionLocal() as db:
        row = db.get(FactoryAttempt, attempt_id)
        row.result = {**row.result, "snapshot": {"server.py": "changed"}}
        db.commit()
    assert signed_in.get(version + "/source").status_code == 409
    assert signed_in.get(version + "/report").status_code == 409
