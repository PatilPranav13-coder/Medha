"""Owner, snapshot, transaction and publication gates; no live network or model."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json

import pytest
from sqlalchemy import func, select

from app.agent import router as agent_api
from app.agent.models import AgentContent, AgentRun
from app.agent.service import content_hash
from app.agent.tools.policy import configure_allowance
from app.db import SessionLocal
from app.gateway.models import ModelProfile
from app.models import Document, DocumentChunk
from app.reproduction import router as reproduction_api, service

BASE = "/api/reproductions"
CSV = "time,distance\n0,1\n1,3\n2,5\n3,7\n"
QUOTE = "The fitted slope is 2 metres per second."


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for module in (agent_api, reproduction_api, service):
        monkeypatch.setattr(module, "settings", replace(module.settings, agent_enabled=True, sandbox_enabled=True))
    with agent_api._rate_lock:
        agent_api._rate_windows.clear()
        agent_api._active_streams.clear()


def inputs(client, *, csv=CSV, quote=QUOTE):
    owner = client.get("/api/auth/me").json()["id"]
    project = client.post("/api/projects", json={"name": "Reproduction fixture"}).json()["id"]
    source = client.post(f"/api/projects/{project}/documents", files={
        "file": ("paper.txt", ("Methods: ordinary least squares. " + quote).encode(), "text/plain")})
    dataset = client.post(f"/api/projects/{project}/documents", files={
        "file": ("observations.csv", csv.encode(), "text/csv")})
    assert source.status_code == dataset.status_code == 201
    with SessionLocal() as db:
        passage = db.scalar(select(DocumentChunk).where(DocumentChunk.document_id == source.json()["id"]))
        passage_id = passage.id
        if db.get(ModelProfile, "reproduction-fixture") is None:
            db.add(ModelProfile(id="reproduction-fixture", provider="openai_compat", base_url="http://fixture.invalid/v1",
                model="scripted-test-only", api_key_env="", context_window=65536, max_output_tokens=8192,
                supports_tools=True, supports_streaming=True, tier="standard", enabled=True))
        configure_allowance(db, owner, service.REQUIRED_TOOLS, service.REQUIRED_PERMISSIONS)
        db.commit()
    return {"project_id": project, "paper_document_id": source.json()["id"],
            "dataset_document_id": dataset.json()["id"], "passage_id": passage_id, "quote": quote,
            "goal": "Recompute the reported least-squares slope from the supplied observations.",
            "method": "linear_regression", "x_column": "time", "y_column": "distance",
            "input_units": {"x_column": "s", "y_column": "m"},
            "target": {"metric": "slope", "value": 2, "absolute_tolerance": 1e-6},
            "profile_id": "reproduction-fixture"}


def create(client, body):
    response = client.post(BASE, json=body)
    assert response.status_code == 201, response.text
    return response.json()


@pytest.mark.parametrize("path,method", [
    ("/config", "GET"), ("", "GET"), ("", "POST"), ("/unknown", "GET"),
    ("/unknown/publish", "POST"), ("/unknown/report", "GET"),
    ("/unknown/export", "GET"), ("/projects/p/documents/d", "GET"),
])
def test_all_read_and_publish_routes_authenticate(client, path, method):
    assert client.request(method, BASE + path).status_code == 401


def test_default_off_flag_hides_authenticated_workflow(signed_in, monkeypatch):
    monkeypatch.setattr(agent_api, "settings", replace(agent_api.settings, agent_enabled=False))
    assert signed_in.get(BASE + "/config").status_code == 404


def test_creation_is_atomic_queueing_with_tainted_source_references(signed_in, monkeypatch):
    body = inputs(signed_in)
    from app.gateway.service import Gateway

    async def no_model(*args, **kwargs):
        raise AssertionError("Inference belongs in the worker")

    monkeypatch.setattr(Gateway, "stream", no_model)
    result = create(signed_in, body)
    run = result["run"]
    assert run["state"] == "queued" and run["steps"] == [] and run["usage"]["tokens"] == 0
    assert run["permissions"]["tainted"] is True
    assert run["permissions"]["preapproved_tools"] == []
    assert result["result"] is None and result["studio_app_id"] is None
    assert CSV not in run["goal"] and QUOTE not in json.dumps(run["acceptance_criteria"])
    assert "csv_text" not in json.dumps(run["acceptance_criteria"])
    with SessionLocal() as db:
        stored = db.get(AgentRun, run["id"])
        contract = stored.flags["reproduction"]
        assert contract["inputs"]["csv_text"] == CSV
        assert contract["dataset"]["text_sha256"] == hashlib.sha256(CSV.encode()).hexdigest()
        rows = list(db.scalars(select(AgentContent).where(AgentContent.run_id == run["id"])))
        assert len(rows) == 5 and all(row.tainted for row in rows)
        assert any(row.content == CSV for row in rows)
        assert "<UNTRUSTED_EVIDENCE>" in stored.checkpoint["messages"][0]["content"]
    listing = signed_in.get(BASE, params={"project_id": body["project_id"]})
    assert listing.status_code == 200 and listing.json()["reproductions"][0]["run"]["id"] == run["id"]


def test_failed_source_staging_rolls_back_entire_run(signed_in, monkeypatch):
    body = inputs(signed_in)
    original, calls = service.store_content, []

    def fail_after_first(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("content_quota_exhausted")
        return original(*args, **kwargs)

    monkeypatch.setattr(service, "store_content", fail_after_first)
    assert signed_in.post(BASE, json=body).status_code == 409
    with SessionLocal() as db:
        assert db.scalar(select(func.count()).select_from(AgentRun)) == 0
        assert db.scalar(select(func.count()).select_from(AgentContent)) == 0


def test_plaintext_original_preserves_bom_and_whitespace(signed_in):
    csv = "\ufefftime,distance\r\n0,1\r\n1,3\r\n2,5\r\n"
    result = create(signed_in, inputs(signed_in, csv=csv))
    with SessionLocal() as db:
        run = db.get(AgentRun, result["run"]["id"])
        assert run.flags["reproduction"]["inputs"]["csv_text"] == csv
        assert run.flags["reproduction"]["dataset"]["sha256"] == hashlib.sha256(csv.encode()).hexdigest()


@pytest.mark.parametrize("mutation", [
    {"quote": "An invented quotation"}, {"passage_id": "missing"},
    {"profile_id": "missing"}, {"target": {"metric": "not_a_metric", "value": 2, "absolute_tolerance": 0.1}},
])
def test_invalid_sources_claims_and_profiles_do_not_create_runs(signed_in, mutation):
    body = {**inputs(signed_in), **mutation}
    assert signed_in.post(BASE, json=body).status_code in {404, 409}
    with SessionLocal() as db:
        assert db.scalar(select(func.count()).select_from(AgentRun)) == 0


@pytest.mark.parametrize("mutation", [
    {"method": "unreviewed_solver"}, {"input_units": {"x_column": "s"}},
    {"column": "time"}, {"target": {"metric": "slope", "value": 2, "absolute_tolerance": -1}},
    {"owner": "other"}, {"preapproved_tools": ["run_python"]},
])
def test_malformed_or_privileged_inputs_are_rejected(signed_in, mutation):
    body = {**inputs(signed_in), **mutation}
    assert signed_in.post(BASE, json=body).status_code == 422


def test_no_sandbox_or_no_owner_grant_fails_closed(signed_in, monkeypatch):
    body = inputs(signed_in)
    monkeypatch.setattr(service, "settings", replace(service.settings, sandbox_enabled=False))
    assert signed_in.post(BASE, json=body).status_code == 409
    monkeypatch.setattr(service, "settings", replace(service.settings, sandbox_enabled=True))
    owner = signed_in.get("/api/auth/me").json()["id"]
    with SessionLocal() as db:
        configure_allowance(db, owner, [], [])
        db.commit()
    assert signed_in.post(BASE, json=body).status_code == 409


def test_corrupt_operator_grant_fails_closed_with_a_sanitized_error(signed_in):
    from app.agent.tools.models import AgentToolAllowance

    body = inputs(signed_in)
    owner = signed_in.get("/api/auth/me").json()["id"]
    with SessionLocal() as db:
        allowance = db.get(AgentToolAllowance, owner)
        allowance.tool_names = "invalid stored grant"
        db.commit()
    response = signed_in.post(BASE, json=body)
    assert response.status_code == 409
    assert "invalid stored grant" not in response.text


def test_oversized_csv_is_rejected_at_details_and_creation(signed_in):
    body = inputs(signed_in, csv="time,distance\n" + "12345,23456\n" * 800)
    detail = signed_in.get(f"{BASE}/projects/{body['project_id']}/documents/{body['dataset_document_id']}")
    assert detail.status_code == 409
    assert signed_in.post(BASE, json=body).status_code == 409


def test_corrupt_original_is_not_replaced_by_extracted_text(signed_in):
    body = inputs(signed_in)
    with SessionLocal() as db:
        document = db.get(Document, body["dataset_document_id"])
        document.sha256 = "a" * 64
        db.commit()
    assert signed_in.post(BASE, json=body).status_code == 409


def test_cross_owner_read_download_creation_and_publish_are_denied(signed_in):
    body = inputs(signed_in)
    result = create(signed_in, body)
    run_id = result["run"]["id"]
    assert signed_in.post("/api/auth/logout").status_code == 204
    assert signed_in.post("/api/auth/register", json={
        "email": "foreign-reproduction@example.com", "password": "another-local-test-password"}).status_code == 201
    for path in (f"/{run_id}", f"/{run_id}/report", f"/{run_id}/export",
                 f"/projects/{body['project_id']}/documents/{body['dataset_document_id']}"):
        assert signed_in.get(BASE + path).status_code == 404
    assert signed_in.post(f"{BASE}/{run_id}/publish").status_code == 404
    assert signed_in.post(BASE, json=body).status_code == 404
    assert signed_in.get(BASE).json() == {"reproductions": []}


def test_generic_approval_cannot_remove_reproduction_criteria(signed_in):
    body = inputs(signed_in)
    result = create(signed_in, body)
    run_id = result["run"]["id"]
    with SessionLocal() as db:
        run = db.get(AgentRun, run_id)
        proposal = {"plan": ["Compute and check the selected method"], "acceptance_criteria": run.acceptance_criteria}
        digest = content_hash(proposal)
        run.state = "waiting_approval"
        run.pending_approval = {"kind": "plan", "action": proposal, "approval_hash": digest}
        db.commit()
    response = signed_in.post(f"/api/agent/runs/{run_id}/approve", json={
        "approval_hash": digest, "acceptance_criteria": [{"description": "Just JSON", "verifier": "schema_check",
                                                          "arguments": {"schema": {"type": "object"}}}]})
    assert response.status_code == 409
    assert signed_in.post(f"/api/agent/runs/{run_id}/approve", json={"approval_hash": digest}).status_code == 200


def test_cancelled_run_keeps_partial_report_but_cannot_publish(signed_in):
    result = create(signed_in, inputs(signed_in))
    run_id = result["run"]["id"]
    assert signed_in.post(f"/api/agent/runs/{run_id}/cancel").status_code == 200
    response = signed_in.get(f"{BASE}/{run_id}/report")
    assert response.status_code == 200 and "partial report" in response.text
    assert "does not establish reproduction" in response.text
    assert response.headers["cache-control"] == "no-store"
    assert signed_in.post(f"{BASE}/{run_id}/publish").status_code == 409
    assert signed_in.get(f"{BASE}/{run_id}/export").status_code == 409


def test_forged_final_report_label_cannot_publish(signed_in):
    result = create(signed_in, inputs(signed_in))
    run_id = result["run"]["id"]
    with SessionLocal() as db:
        run = db.get(AgentRun, run_id)
        run.state = "succeeded"
        run.final_report = {"text": "All done", "verification": {"status": "verified", "checks": []}}
        db.commit()
    assert signed_in.post(f"{BASE}/{run_id}/publish").status_code == 409
