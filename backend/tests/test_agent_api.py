"""Owner-scoped queue controls and resumable event streams; no live inference."""
from __future__ import annotations

import json
import secrets
from dataclasses import replace
from datetime import timedelta

import pytest
from sqlalchemy import select

from . import signup_details

from app.agent import router as agent_api
from app.agent.models import AgentEvent, AgentRun, AgentStep
from app.agent.service import content_hash
from app.core.security import session_digest
from app.db import SessionLocal
from app.gateway.models import ModelProfile, UserModelAllowance
from app.models import AccountSession, utc_now


BASE = "/api/agent/runs"
CRITERIA = [{"description": "The result has the requested shape.", "verifier": "schema_check",
             "arguments": {"schema": {"type": "object"}}}]


@pytest.fixture(autouse=True)
def reset_agent_limits(monkeypatch):
    with agent_api._rate_lock:
        agent_api._rate_windows.clear()
        agent_api._active_streams.clear()
    monkeypatch.setattr(agent_api, "STREAM_POLL_SECONDS", 0.001)
    monkeypatch.setattr(agent_api, "STREAM_MAX_SECONDS", 1.0)
    yield
    with agent_api._rate_lock:
        agent_api._rate_windows.clear()
        agent_api._active_streams.clear()


def _flags(monkeypatch, enabled=True, frontier=False):
    from app.gateway import profiles

    for module in (agent_api, profiles):
        monkeypatch.setattr(module, "settings", replace(module.settings,
            agent_enabled=enabled, frontier_enabled=frontier))


def _create(client, **changes):
    response = client.post(BASE, json={"goal": "Explain this deterministic example.", **changes})
    assert response.status_code == 201, response.text
    return response.json()


def _edit(run_id, **changes):
    with SessionLocal() as db:
        run = db.get(AgentRun, run_id)
        for name, value in changes.items():
            setattr(run, name, value)
        db.commit()


def _event(run_id, kind, payload):
    with SessionLocal() as db:
        row = AgentEvent(run_id=run_id, kind=kind, payload=payload)
        db.add(row)
        db.commit()
        return row.id


def _frames(response):
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    frames = []
    for block in response.text.split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in lines:
            frames.append({"event": lines["event"], "id": int(lines["id"]) if "id" in lines else None,
                           "data": json.loads(lines["data"])})
    return frames


def _other_owner(client):
    assert client.post("/api/auth/logout").status_code == 204
    response = client.post("/api/auth/register", json=signup_details("other-agent@example.com", "another-local-test-password"))
    assert response.status_code == 201
    return response.json()["id"]


def _endpoints(run_id="missing"):
    return [("POST", BASE, {"goal": "A bounded task"}), ("GET", BASE, None),
            ("GET", f"{BASE}/{run_id}", None), ("GET", f"{BASE}/{run_id}/events", None),
            *[("POST", f"{BASE}/{run_id}/{action}", None) for action in ("pause", "resume", "cancel")],
            ("POST", f"{BASE}/{run_id}/approve", {"approval_hash": "a" * 64})]


@pytest.mark.parametrize("enabled", [False, True])
def test_every_agent_endpoint_requires_authentication(client, monkeypatch, enabled):
    _flags(monkeypatch, enabled)
    for method, path, body in _endpoints():
        assert client.request(method, path, json=body).status_code == 401


def test_disabled_flag_hides_all_authenticated_agent_endpoints(signed_in, monkeypatch):
    _flags(monkeypatch, False)
    for method, path, body in _endpoints():
        assert signed_in.request(method, path, json=body).status_code == 404


def test_creation_only_queues_work_with_owner_and_safe_bounds(signed_in, monkeypatch):
    from app.gateway.service import Gateway

    _flags(monkeypatch)

    async def no_inference(*_args, **_kwargs):
        raise AssertionError("The request handler must not call a model")

    monkeypatch.setattr(Gateway, "complete", no_inference)
    project = signed_in.post("/api/projects", json={"name": "Agent evidence"}).json()
    run = _create(signed_in, project_id=project["id"], acceptance_criteria=CRITERIA)
    user_id = signed_in.get("/api/auth/me").json()["id"]
    assert run["state"] == "queued"
    assert run["steps"] == []
    assert run["final_report"] is None
    assert run["bounds"]["max_steps"] == 40
    assert run["bounds"]["max_tokens"] == 50_000
    assert run["usage"]["tokens"] == 0
    with SessionLocal() as db:
        row = db.get(AgentRun, run["id"])
        assert row.user_id == user_id
        assert row.project_id == project["id"]
        assert row.flags["tool_allowlist"] == []
        assert row.flags["preapproved_tools"] == []
        assert db.scalar(select(AgentStep).where(AgentStep.run_id == row.id)) is None
    assert "checkpoint" not in run and "lease_token" not in run


@pytest.mark.parametrize("changes", [
    {"owner": "another-owner"}, {"state": "succeeded"}, {"checkpoint": {"phase": "act"}},
    {"goal": ""}, {"bounds": {"max_steps": 0}}, {"bounds": {"max_tokens": True}},
    {"bounds": {"max_seconds": 86_401}}, {"bounds": {"max_cost_usd": "NaN"}},
    {"tool_allowlist": ["../../run"]}, {"preapproved_tools": ["run_python"]},
])
def test_invalid_or_privileged_run_inputs_are_rejected(signed_in, monkeypatch, changes):
    _flags(monkeypatch)
    response = signed_in.post(BASE, json={"goal": "A bounded task", **changes})
    assert response.status_code == 422
    with SessionLocal() as db:
        assert db.scalar(select(AgentRun)) is None


def test_list_pagination_is_bounded_and_only_returns_current_owner(signed_in, monkeypatch):
    _flags(monkeypatch)
    first = _create(signed_in, goal="First task")
    second = _create(signed_in, goal="Second task")
    third = _create(signed_in, goal="Third task")
    assert [row["id"] for row in signed_in.get(BASE).json()["runs"]] == [third["id"], second["id"], first["id"]]
    assert [row["id"] for row in signed_in.get(BASE, params={"limit": 1, "offset": 1}).json()["runs"]] == [second["id"]]
    for params in ({"limit": 0}, {"limit": 101}, {"offset": -1}, {"offset": 1_000_001}):
        assert signed_in.get(BASE, params=params).status_code == 422
    _other_owner(signed_in)
    assert signed_in.get(BASE).json() == {"runs": []}
    own = _create(signed_in)
    assert [row["id"] for row in signed_in.get(BASE).json()["runs"]] == [own["id"]]


def test_other_owner_cannot_read_stream_or_control_a_run_or_use_its_project(signed_in, monkeypatch):
    _flags(monkeypatch)
    project = signed_in.post("/api/projects", json={"name": "Private project"}).json()
    run = _create(signed_in, project_id=project["id"])
    _other_owner(signed_in)
    for method, path, body in _endpoints(run["id"])[2:]:
        response = signed_in.request(method, path, json=body)
        assert response.status_code == 404
        assert "text/event-stream" not in response.headers.get("content-type", "")
    assert signed_in.post(BASE, json={"goal": "Use project", "project_id": project["id"]}).status_code == 404
    with SessionLocal() as db:
        assert db.get(AgentRun, run["id"]).state == "queued"


def test_creation_obeys_profile_allowance_and_frontier_flag(signed_in, monkeypatch):
    _flags(monkeypatch)
    owner = signed_in.get("/api/auth/me").json()["id"]
    with SessionLocal() as db:
        for profile_id, tier in (("available", "cheap"), ("other-profile", "cheap"), ("frontier", "frontier")):
            db.add(ModelProfile(id=profile_id, provider="openai_compat", base_url="https://fixture.invalid/v1",
                                model="fixture-model", tier=tier, enabled=True))
        db.add(UserModelAllowance(user_id=owner, profile_ids=["available", "frontier"], max_tier="frontier"))
        db.commit()
    _create(signed_in, profile_id="available")
    for profile_id in ("other-profile", "frontier", "nonexistent"):
        assert signed_in.post(BASE, json={"goal": "A task", "profile_id": profile_id}).status_code == 409
    _flags(monkeypatch, frontier=True)
    _create(signed_in, profile_id="frontier")


def test_pause_resume_and_cancel_preserve_partial_report_and_cancel_is_idempotent(signed_in, monkeypatch):
    _flags(monkeypatch)
    run = _create(signed_in)
    _edit(run["id"], partial_report="The partial calculation is available.")
    assert signed_in.post(f"{BASE}/{run['id']}/pause").json()["state"] == "paused"
    assert signed_in.post(f"{BASE}/{run['id']}/resume").json()["state"] == "queued"
    response = signed_in.post(f"{BASE}/{run['id']}/cancel")
    assert response.status_code == 200
    cancelled = response.json()
    assert cancelled["state"] == "cancelled"
    assert cancelled["final_report"]["text"] == "The partial calculation is available."
    assert cancelled["final_report"]["verification"]["status"] == "unverified"
    assert signed_in.post(f"{BASE}/{run['id']}/cancel").json() == cancelled
    for action in ("resume", "pause", "approve"):
        kwargs = {"json": {"approval_hash": "a" * 64}} if action == "approve" else {}
        assert signed_in.post(f"{BASE}/{run['id']}/{action}", **kwargs).status_code == 409


def test_uncertain_tool_outcome_cannot_be_resumed_by_api(signed_in, monkeypatch):
    _flags(monkeypatch)
    run = _create(signed_in)
    _edit(run["id"], state="paused", error_code="uncertain_tool_outcome")
    assert signed_in.post(f"{BASE}/{run['id']}/resume").status_code == 409
    assert signed_in.get(f"{BASE}/{run['id']}").json()["state"] == "paused"


def test_plan_approval_displays_exact_proposal_and_accepts_owner_criteria_edit(signed_in, monkeypatch):
    _flags(monkeypatch)
    run = _create(signed_in)
    action = {"plan": ["Produce the requested document"], "acceptance_criteria": CRITERIA}
    digest = content_hash(action)
    proposal = {"kind": "plan", "action": action, "approval_hash": digest}
    _edit(run["id"], state="waiting_approval", pending_approval=proposal)
    assert signed_in.get(f"{BASE}/{run['id']}").json()["pending_approval"] == proposal
    assert signed_in.post(f"{BASE}/{run['id']}/approve", json={"approval_hash": "f" * 64}).status_code == 409
    edited = [{**CRITERIA[0], "description": "Return the complete required document."}]
    approved = signed_in.post(f"{BASE}/{run['id']}/approve", json={
        "approval_hash": digest, "acceptance_criteria": edited,
    })
    assert approved.status_code == 200
    assert approved.json()["acceptance_criteria"] == edited
    assert approved.json()["pending_approval"] is None
    assert approved.json()["state"] == "queued"
    assert signed_in.post(f"{BASE}/{run['id']}/approve", json={"approval_hash": digest}).status_code == 409


def test_tool_approval_cannot_change_action_and_paused_approval_remains_pending(signed_in, monkeypatch):
    _flags(monkeypatch)
    run = _create(signed_in)
    action = {"name": "run_python", "arguments": {"code": "print(1 + 1)"}}
    digest = content_hash(action)
    proposal = {"kind": "tool", "action": action, "approval_hash": digest}
    _edit(run["id"], state="waiting_approval", pending_approval=proposal)
    assert signed_in.post(f"{BASE}/{run['id']}/pause").json()["state"] == "paused"
    assert signed_in.post(f"{BASE}/{run['id']}/approve", json={"approval_hash": digest}).status_code == 409
    resumed = signed_in.post(f"{BASE}/{run['id']}/resume").json()
    assert resumed["state"] == "waiting_approval" and resumed["pending_approval"] == proposal
    assert signed_in.post(f"{BASE}/{run['id']}/approve", json={
        "approval_hash": digest, "action": {"name": "another_tool"},
    }).status_code == 422
    assert signed_in.post(f"{BASE}/{run['id']}/approve", json={
        "approval_hash": digest, "acceptance_criteria": CRITERIA,
    }).status_code == 409
    assert signed_in.post(f"{BASE}/{run['id']}/approve", json={"approval_hash": digest}).status_code == 200
    with SessionLocal() as db:
        assert db.get(AgentRun, run["id"]).checkpoint["approved_action_hash"] == digest


def test_event_stream_replays_named_events_in_order_with_cursor_and_owner_scope(signed_in, monkeypatch):
    _flags(monkeypatch)
    run = _create(signed_in)
    other = _create(signed_in)
    first = _event(run["id"], "step_started", {"sequence": 1})
    _event(other["id"], "text_delta", {"text": "Another run's output"})
    second = _event(run["id"], "text_delta", {"text": "One\ntwo", "run_id": "forged"})
    third = _event(run["id"], "done", {"state": "succeeded"})
    _edit(run["id"], state="succeeded")
    response = signed_in.get(f"{BASE}/{run['id']}/events", params={"after": first})
    frames = _frames(response)
    assert [(frame["id"], frame["event"]) for frame in frames] == [(second, "text_delta"), (third, "done")]
    assert frames[0]["data"] == {"text": "One\ntwo", "run_id": run["id"]}
    assert "Another run's output" not in response.text
    assert response.headers["cache-control"] == "no-store"
    resumed = signed_in.get(f"{BASE}/{run['id']}/events", params={"after": first}, headers={"Last-Event-ID": str(second)})
    assert [frame["id"] for frame in _frames(resumed)] == [third]
    assert _frames(signed_in.get(f"{BASE}/{run['id']}/events", params={"after": third})) == []
    assert agent_api._active_streams == {}


@pytest.mark.parametrize("cursor", ["-1", "abc", "1.1", str(2**63)])
def test_event_query_cursor_is_bounded_integer(signed_in, monkeypatch, cursor):
    _flags(monkeypatch)
    run = _create(signed_in)
    assert signed_in.get(f"{BASE}/{run['id']}/events", params={"after": cursor}).status_code == 422


@pytest.mark.parametrize("cursor", ["", "-1", "+1", "1e2", "1 2", str(2**63), "0" * 20])
def test_last_event_id_rejects_invalid_or_unbounded_cursor(signed_in, monkeypatch, cursor):
    _flags(monkeypatch)
    run = _create(signed_in)
    assert signed_in.get(f"{BASE}/{run['id']}/events", headers={"Last-Event-ID": cursor}).status_code == 422


def test_stream_rechecks_revoked_session_before_next_batch(signed_in, monkeypatch):
    _flags(monkeypatch)
    run = _create(signed_in)
    before = _event(run["id"], "text_delta", {"text": "Visible before revocation"})
    original = agent_api._session_valid
    sessions = []

    def recheck(db, token, digest, owner):
        sessions.append(db)
        if len(sessions) == 2:
            db.delete(db.get(AccountSession, digest))
            db.add(AgentEvent(run_id=run["id"], kind="text_delta", payload={"text": "Private after revocation"}))
            db.commit()
        return original(db, token, digest, owner)

    monkeypatch.setattr(agent_api, "_session_valid", recheck)
    response = signed_in.get(f"{BASE}/{run['id']}/events")
    frames = _frames(response)
    assert any(frame["id"] == before for frame in frames)
    assert frames[-1]["data"]["code"] == "session_expired"
    assert "Private after revocation" not in response.text
    assert len(sessions) == 2 and sessions[0] is not sessions[1]
    assert agent_api._active_streams == {}
    assert signed_in.get(BASE).status_code == 401


def test_stream_checks_database_session_expiry_before_emitting_any_record(signed_in, monkeypatch):
    _flags(monkeypatch)
    run = _create(signed_in)
    _event(run["id"], "text_delta", {"text": "Expired-session private output"})
    digest = session_digest(signed_in.cookies.get("medha_session"))
    with SessionLocal() as db:
        db.get(AccountSession, digest).expires_at = utc_now() - timedelta(seconds=1)
        db.commit()
    response = signed_in.get(f"{BASE}/{run['id']}/events")
    frames = _frames(response)
    assert len(frames) == 1 and frames[0]["data"]["code"] == "session_expired"
    assert "Expired-session private output" not in response.text


def test_private_worker_state_and_known_credentials_never_reach_run_or_event_views(signed_in, monkeypatch, caplog):
    _flags(monkeypatch)
    run = _create(signed_in)
    credential = secrets.token_urlsafe(32)
    env_name = "MEDHA_AGENT_API_TEST_CREDENTIAL"
    monkeypatch.setenv(env_name, credential)
    with SessionLocal() as db:
        db.add(ModelProfile(id="credential-profile", provider="openai_compat", base_url="https://fixture.invalid/v1",
                            model="fixture-model", api_key_env=env_name, tier="cheap", enabled=True))
        db.add(AgentStep(run_id=run["id"], sequence=1, type="model_call", status="completed",
            input_preview="Public input", output_preview="Public output", data={"provider_state": {"opaque": "private-step-continuation"}}))
        db.commit()
    hidden = {"provider_state": {"opaque": "private-provider-continuation"},
              "lease_token": "private-worker-lease", "encrypted_content": "private-encrypted-content"}
    _edit(run["id"], state="paused", partial_report=f"Partial result {credential}",
          final_report={"text": "Report", "details": [hidden]}, checkpoint=hidden)
    _event(run["id"], "text_delta", {"text": credential, "details": [hidden], credential: "sensitive-key"})
    detail = signed_in.get(f"{BASE}/{run['id']}")
    listing = signed_in.get(BASE)
    stream = signed_in.get(f"{BASE}/{run['id']}/events")
    combined = detail.text + listing.text + stream.text + caplog.text
    for value in (credential, "private-provider-continuation", "private-worker-lease", "private-encrypted-content", "private-step-continuation"):
        assert value not in combined
    assert "[REDACTED]" in detail.text and "[REDACTED]" in stream.text
    assert "data" not in detail.json()["steps"][0]


def test_input_credential_is_rejected_without_persisting_or_echoing_it(signed_in, monkeypatch, caplog):
    _flags(monkeypatch)
    credential = secrets.token_urlsafe(32)
    monkeypatch.setenv("MEDHA_AI_API_KEY", credential)
    response = signed_in.post(BASE, json={"goal": f"Save this {credential}"})
    assert response.status_code == 409
    assert credential not in response.text + caplog.text
    with SessionLocal() as db:
        assert db.scalar(select(AgentRun)) is None


def test_unexpected_service_error_does_not_echo_provider_or_tool_content(signed_in, monkeypatch):
    _flags(monkeypatch)
    credential = secrets.token_urlsafe(32)

    def rejected(*_args, **_kwargs):
        raise ValueError(f"Provider failure with private content {credential}")

    monkeypatch.setattr(agent_api, "create_run", rejected)
    response = signed_in.post(BASE, json={"goal": "A task"})
    assert response.status_code == 409 and credential not in response.text


def test_read_limit_does_not_block_cancel_and_limits_are_owner_scoped(signed_in, monkeypatch):
    _flags(monkeypatch)
    monkeypatch.setattr(agent_api, "RATE_LIMITS", {**agent_api.RATE_LIMITS, "read": 2})
    run = _create(signed_in)
    assert signed_in.get(BASE).status_code == 200
    assert signed_in.get(BASE).status_code == 200
    limited = signed_in.get(BASE)
    assert limited.status_code == 429 and limited.headers["retry-after"] == "60"
    assert signed_in.post(f"{BASE}/{run['id']}/cancel").status_code == 200
    _other_owner(signed_in)
    assert signed_in.get(BASE).status_code == 200


def test_event_openings_are_rate_limited_and_completed_streams_release_slots(signed_in, monkeypatch):
    _flags(monkeypatch)
    monkeypatch.setattr(agent_api, "RATE_LIMITS", {**agent_api.RATE_LIMITS, "events": 2})
    run = _create(signed_in)
    _edit(run["id"], state="paused")
    for _ in range(2):
        assert signed_in.get(f"{BASE}/{run['id']}/events").status_code == 200
        assert agent_api._active_streams == {}
    assert signed_in.get(f"{BASE}/{run['id']}/events").status_code == 429


def test_event_concurrency_limit_releases_after_explicit_disconnect_cleanup(signed_in, monkeypatch):
    _flags(monkeypatch)
    run = _create(signed_in)
    _edit(run["id"], state="paused")
    owner = signed_in.get("/api/auth/me").json()["id"]
    first = agent_api._take_stream(owner)
    second = agent_api._take_stream(owner)
    assert signed_in.get(f"{BASE}/{run['id']}/events").status_code == 429
    agent_api._release_stream(owner, first)
    assert signed_in.get(f"{BASE}/{run['id']}/events").status_code == 200
    agent_api._release_stream(owner, second)
    assert agent_api._active_streams == {}
