"""Private application source, run and event delivery use the existing sessions."""
from dataclasses import replace

from fastapi.testclient import TestClient

from . import signup_details

from app.db import SessionLocal
from app.factory import router
from app.factory.models import FactoryAttempt, FactoryRun


def test_factory_endpoints_enforce_owner_and_project_identity(signed_in, monkeypatch):
    client = signed_in
    monkeypatch.setattr(router, "settings", replace(router.settings, agent_enabled=True))
    owner_project = client.post("/api/projects", json={"name": "First project"}).json()["id"]
    prefix = "/api/projects/" + owner_project + "/factory"
    run = client.post(prefix, json={"description": "Create a research notebook", "platforms": ["web"]})
    assert run.status_code == 201
    run_id = run.json()["id"]
    path = prefix + "/" + run_id
    check = client.post(path + "/control", json={"action": "cancel"})
    assert check.json()["status"] == "cancelled"
    events = client.get(path + "/events")
    assert events.status_code == 200 and "event: factory" in events.text
    assert client.get(path + "/events", headers={"Last-Event-ID": "-1"}).status_code == 422
    assert client.get(path + "/source").status_code == 409
    assert client.get(path + "/builds/web").status_code == 404
    with SessionLocal() as db:
        row = FactoryAttempt(run_id=run_id, task_key="frontend", role="frontend", revision=1,
                             status="completed", reserved=0, result={"files": {"app.js": "export const answer = 42;\n"}})
        db.add(row)
        db.commit()
        attempt = row.id
    patch = client.get(path + "/attempts/" + attempt + "/patch")
    assert patch.status_code == 200 and "+++ b/app.js" in patch.text
    second = client.post("/api/projects", json={"name": "Other project"}).json()["id"]
    second_path = path.replace(owner_project, second)
    assert client.get(second_path).status_code == 404
    assert client.get(second_path + "/attempts/" + attempt + "/patch").status_code == 404
    anonymous = TestClient(client.app)
    assert anonymous.get(path).status_code == 401
    assert anonymous.post("/api/auth/register", json=signup_details("outsider@example.org", "local-fixture-password")).status_code == 201
    assert anonymous.get(prefix).status_code == 404
    for suffix in ["", "/source", "/events", "/builds/web", "/attempts/" + attempt + "/source",
                   "/builds/web?attempt_id=" + attempt, "/attempts/" + attempt + "/patch"]:
        assert anonymous.get(path + suffix).status_code == 404
    assert anonymous.post(path + "/control", json={"action": "retry"}).status_code == 404
    assert anonymous.get(prefix + "/catalog").status_code == 404
    assert client.get(path + "/events", params={"after": 2**63 - 1}).text == ""


def test_private_model_selection_and_factory_enablement(signed_in, monkeypatch):
    project = signed_in.post("/api/projects", json={"name": "Model settings"}).json()["id"]
    path = f"/api/projects/{project}/factory"
    body = {"description": "Build a simple web application", "platforms": ["web"]}
    monkeypatch.setattr(router, "settings", replace(router.settings, agent_enabled=False))
    assert signed_in.get(path + "/catalog").json()["enabled"] is False
    assert signed_in.post(path, json=body).status_code == 503
    monkeypatch.setattr(router, "settings", replace(router.settings, agent_enabled=True))
    assert signed_in.post(path, json={**body, "model": "unavailable-profile"}).status_code == 422
    for invalid in [{"max_parallel": 9}, {"token_budget": 0}, {"platforms": []}, {"override_worker": "x"}]:
        assert signed_in.post(path, json={**body, **invalid}).status_code == 422
    with SessionLocal() as db:
        assert db.query(FactoryRun).count() == 0


def test_downloaded_patch_recreates_the_recorded_bytes(signed_in, tmp_path):
    import subprocess
    from app.factory import engine

    project = signed_in.post("/api/projects", json={"name": "Patch fidelity"}).json()["id"]
    user = signed_in.get("/api/auth/me").json()["id"]
    files = {"tests/__init__.py": "", "notes with spaces.md": "a\r\nb\u2028c",
             "final.txt": "keep\r\nthese\r\n", "last.txt": "unterminated"}
    with SessionLocal() as db:
        run = engine.create_run(db, project, user, "Build an application", ["web"], 1, 5000)
        prefix = f"/api/projects/{project}/factory/{run.id}"
        attempt = FactoryAttempt(run_id=run.id, task_key="web", role="web", revision=1,
                                 status="completed", reserved=0, result={"files": files})
        db.add(attempt)
        db.commit()
        attempt_id = attempt.id

    patch = signed_in.get(f"{prefix}/attempts/{attempt_id}/patch")
    assert patch.status_code == 200
    subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], cwd=tmp_path, input=patch.content, check=True)
    assert {path: (tmp_path / path).read_bytes() for path in files} == {p: s.encode() for p, s in files.items()}


def test_run_list_and_downloads_do_not_read_agent_history(signed_in):
    from sqlalchemy import event
    from app.db import engine as database
    from app.factory import engine

    project = signed_in.post("/api/projects", json={"name": "Summaries"}).json()["id"]
    user = signed_in.get("/api/auth/me").json()["id"]
    with SessionLocal() as db:
        run = engine.create_run(db, project, user, "Download only what was requested", ["web"], 1, 5000)
        run.files = {"server.py": "print(1)\n"}
        db.commit()
        run_id = run.id
    statements = []
    def record(_conn, _cursor, statement, _parameters, _context, _executemany):
        statements.append(statement)
    base = f"/api/projects/{project}/factory"
    event.listen(database, "before_cursor_execute", record)
    try:
        response = signed_in.get(base)
        assert response.status_code == 200 and response.json()[0]["id"] == run_id
        assert not any("factory_runs.files" in sql or "factory_runs.plan" in sql for sql in statements)
        statements.clear()
        assert signed_in.get(f"{base}/{run_id}/source").status_code == 200
        assert signed_in.get(f"{base}/{run_id}/builds/web").status_code == 404
        assert not any(table in sql for sql in statements for table in ("factory_attempts", "factory_events", "factory_tasks"))
    finally:
        event.remove(database, "before_cursor_execute", record)


def test_requested_full_stack_cannot_be_downgraded(signed_in, monkeypatch):
    from app.factory import planning
    from .test_factory_demo import fixture_plan, WEBSITE
    import pytest

    monkeypatch.setattr(router, "settings", replace(router.settings, agent_enabled=True))
    project = signed_in.post("/api/projects", json={"name": "Required profile"}).json()["id"]
    path = f"/api/projects/{project}/factory"
    profiles = signed_in.get(path + "/catalog").json()["runtime_profiles"]
    assert {p["selector"] for p in profiles} == {"node_server@1", "node_web@1", "python_app@1", "python_pdf@1"}
    body = {"description": WEBSITE, "platforms": ["web"], "web_runtime": "typescript"}
    for invalid in ({"web_runtime": "custom"}, {"image": "local"}, {"platforms": ["ios"]}):
        assert signed_in.post(path, json={**body, **invalid}).status_code == 422
    with pytest.raises(ValueError, match="client.ts"):
        planning.validate_plan(fixture_plan(WEBSITE), ["web"], "typescript")
    run = signed_in.post(path, json=body).json()
    assert run["web_runtime"] == "typescript"
    change = {"action": "revise", "instruction": "Change platform", "platforms": ["ios"]}
    assert signed_in.post(path + "/" + run["id"] + "/control", json=change).status_code == 409
