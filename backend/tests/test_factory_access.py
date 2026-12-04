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
    for suffix in ["", "/source", "/events", "/builds/web", "/attempts/" + attempt + "/patch"]:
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
