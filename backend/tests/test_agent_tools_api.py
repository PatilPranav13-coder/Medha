"""Tool discovery shares authenticated, owner-scoped agent controls."""
from dataclasses import replace

import pytest
from sqlalchemy import func, select

from app.agent import router as agent_api
from app.agent.tools.models import AgentToolAllowance
from app.db import SessionLocal
from app.sandbox.models import SandboxJob
from .test_agent_api import _create, _flags as _base_flags, _other_owner, reset_agent_limits as _reset_agent_limits

reset_agent_limits = _reset_agent_limits
PATH = "/api/agent/tools"


def _flags(monkeypatch, enabled=True):
    from app.agent.tools import registry
    _base_flags(monkeypatch, enabled)
    monkeypatch.setattr(registry, "settings", replace(registry.settings, agent_enabled=enabled))


@pytest.mark.parametrize("enabled", [False, True])
def test_tool_catalog_requires_authentication(client, monkeypatch, enabled):
    _flags(monkeypatch, enabled)
    assert client.get(PATH).status_code == 401


def test_tool_catalog_is_hidden_when_agent_flag_is_off(signed_in, monkeypatch):
    _flags(monkeypatch, False)
    assert signed_in.get(PATH).status_code == 404


def test_tool_catalog_exposes_safe_local_defaults_without_execution(signed_in, monkeypatch):
    _flags(monkeypatch)
    response = signed_in.get(PATH)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    tools = {tool["name"]: tool for tool in response.json()["tools"]}
    assert {name for name, tool in tools.items() if tool["available"]} == {
        "context_fetch", "project_search", "evidence_search", "memory_read", "csv_summary",
        "linear_regression", "brayton_sweep", "decay_ode"}
    assert all(tool["description"] and tool["permission"] for tool in tools.values())
    assert not tools["paper_search"]["available"]
    assert not tools["memory_write"]["available"]
    with SessionLocal() as db:
        assert db.scalar(select(func.count()).select_from(SandboxJob)) == 0


def test_catalog_uses_each_owners_policy_and_an_empty_policy_revokes_defaults(signed_in, monkeypatch):
    _flags(monkeypatch)
    owner = signed_in.get("/api/auth/me").json()["id"]
    with SessionLocal() as db:
        db.add(AgentToolAllowance(user_id=owner, tool_names=["memory_write"], permissions=["memory:write"]))
        db.commit()
    tools = signed_in.get(PATH).json()["tools"]
    assert [tool["name"] for tool in tools if tool["available"]] == ["memory_write"]
    second_owner = _other_owner(signed_in)
    tools = signed_in.get(PATH).json()["tools"]
    assert not next(tool for tool in tools if tool["name"] == "memory_write")["available"]
    with SessionLocal() as db:
        db.add(AgentToolAllowance(user_id=second_owner, tool_names=[], permissions=[]))
        db.commit()
    assert not any(tool["available"] for tool in signed_in.get(PATH).json()["tools"])


def test_catalog_uses_agent_read_rate_limit(signed_in, monkeypatch):
    _flags(monkeypatch)
    monkeypatch.setattr(agent_api, "RATE_LIMITS", {**agent_api.RATE_LIMITS, "read": 1})
    assert signed_in.get(PATH).status_code == 200
    assert signed_in.get(PATH).status_code == 429


def test_public_run_permissions_do_not_expose_worker_fencing_or_private_flags(signed_in, monkeypatch):
    _flags(monkeypatch)
    run = _create(signed_in, tool_allowlist=["memory_read", "paper_search"], preapproved_tools=["paper_search"])
    assert run["permissions"] == {"tool_allowlist": ["memory_read", "paper_search"],
                                  "preapproved_tools": ["paper_search"], "tainted": False}
    assert "flags" not in run and "lease_token" not in run and "checkpoint" not in run


def test_sandbox_tool_catalog_requires_both_flag_and_owner_grant(signed_in, monkeypatch):
    from app.agent.tools import builtins
    _flags(monkeypatch)
    owner = signed_in.get("/api/auth/me").json()["id"]
    with SessionLocal() as db:
        db.add(AgentToolAllowance(user_id=owner, tool_names=["workspace_read"], permissions=["workspace:read"]))
        db.commit()
    monkeypatch.setattr(builtins, "settings", replace(builtins.settings, sandbox_enabled=False))
    assert not next(tool for tool in signed_in.get(PATH).json()["tools"] if tool["name"] == "workspace_read")["available"]
    monkeypatch.setattr(builtins, "settings", replace(builtins.settings, sandbox_enabled=True))
    assert next(tool for tool in signed_in.get(PATH).json()["tools"] if tool["name"] == "workspace_read")["available"]
