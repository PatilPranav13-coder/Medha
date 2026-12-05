"""Production registry wired through plans, approvals, leases and durable steps."""
import asyncio
from dataclasses import replace

import pytest
from sqlalchemy import select

from app.agent import context_manager
from app.agent.models import AgentRun
from app.agent.schemas import ApprovalRequest
from app.agent.service import approve_run
from app.agent.tools.models import AgentToolAllowance, AgentToolAudit
from app.models import Memory
from .test_agent_queue import isolated_agent_database
from .test_agent_worker import (load, new_run, plan_and_approve,
    plan_events, ScriptedGateway, steps, text_events, tool_events, worker)


@pytest.fixture
def database(tmp_path, monkeypatch):
    from app.agent import worker as worker_module
    from app.agent.tools import registry
    for module in (worker_module, registry):
        monkeypatch.setattr(module, "settings", replace(module.settings, agent_enabled=True))
    with isolated_agent_database(tmp_path) as factory:
        yield factory


def grant(factory, names, permissions):
    with factory() as db:
        row = db.get(AgentToolAllowance, "owner-one")
        if row is None:
            row = AgentToolAllowance(user_id="owner-one", tool_names=names, permissions=permissions)
            db.add(row)
        else:
            row.tool_names, row.permissions = names, permissions
            row.revision += 1
        db.commit()


def memory_call():
    return {"id": "write-note", "name": "memory_write",
            "arguments": {"label": "Fixture note", "content": "A measured fixture observation."}}


def test_default_worker_uses_validated_computations_and_records_audit(database):
    run_id = new_run(database, tool_allowlist=["csv_summary"])
    call = {"id": "calculate", "name": "csv_summary", "arguments": {"csv_text": "x\n1\n2\n3\n", "column": "x"}}
    gateway = ScriptedGateway([plan_events(), tool_events(call), text_events("The computed mean is 2.")])
    agent = worker(database, gateway)
    plan_and_approve(database, agent, run_id)
    assert asyncio.run(agent.process_one())
    assert load(database, run_id).state == "succeeded"
    result = next(step.data["result"] for step in steps(database, run_id) if step.type == "tool_call")
    assert result["metrics"]["mean"] == 2
    with database() as db:
        records = list(db.scalars(select(AgentToolAudit).where(AgentToolAudit.run_id == run_id)))
        assert {"authorized", "completed"} <= {record.outcome for record in records}
        assert all(record.user_id == "owner-one" and record.argument_hash and record.action_hash for record in records)
        assert all("csv_text" not in vars(record) for record in records)


def test_tainted_memory_write_uses_exact_policy_bound_approval(database):
    grant(database, ["memory_write"], ["memory:write"])
    run_id = new_run(database, tool_allowlist=["memory_write"], preapproved_tools=["memory_write"])
    with database() as db:
        run = db.get(AgentRun, run_id)
        run.flags = {**run.flags, "tainted": True}
        db.commit()
    gateway = ScriptedGateway([plan_events(), tool_events(memory_call()), text_events("The note was saved.")])
    agent = worker(database, gateway)
    plan_and_approve(database, agent, run_id)
    assert asyncio.run(agent.process_one())
    pending = load(database, run_id)
    assert pending.state == "waiting_approval"
    assert len(pending.pending_approval["action"]["policy_hash"]) == 64
    with database() as db:
        assert list(db.scalars(select(Memory))) == []
        approve_run(db, "owner-one", run_id, ApprovalRequest(approval_hash=pending.pending_approval["approval_hash"]))
    assert asyncio.run(agent.process_one())
    assert load(database, run_id).state == "succeeded"
    with database() as db:
        notes = list(db.scalars(select(Memory)))
        assert len(notes) == 1 and notes[0].user_id == "owner-one"
        records = list(db.scalars(select(AgentToolAudit).where(AgentToolAudit.run_id == run_id)))
        assert any(record.outcome == "approval_required" for record in records)
        assert any(record.outcome == "authorized" and record.approved_by == "owner-one" for record in records)


def test_revocation_after_approval_prevents_the_memory_effect(database):
    grant(database, ["memory_write"], ["memory:write"])
    run_id = new_run(database, tool_allowlist=["memory_write"])
    with database() as db:
        run = db.get(AgentRun, run_id)
        run.flags = {**run.flags, "tainted": True}
        db.commit()
    gateway = ScriptedGateway([plan_events(), tool_events(memory_call()), text_events("The owner revoked this tool.")])
    agent = worker(database, gateway)
    plan_and_approve(database, agent, run_id)
    assert asyncio.run(agent.process_one())
    pending = load(database, run_id).pending_approval
    with database() as db:
        approve_run(db, "owner-one", run_id, ApprovalRequest(approval_hash=pending["approval_hash"]))
    grant(database, [], [])
    assert asyncio.run(agent.process_one())
    with database() as db:
        assert list(db.scalars(select(Memory))) == []
        assert any(record.outcome == "permission_denied" for record in db.scalars(
            select(AgentToolAudit).where(AgentToolAudit.run_id == run_id)))
    tool_step = next(step for step in steps(database, run_id) if step.type == "tool_call")
    assert tool_step.data["result"]["error"]["code"] == "permission_denied"


def test_automatic_notes_read_cannot_bypass_owner_tool_policy(database, monkeypatch):
    from app.agent.tools import builtins
    from app.sandbox.client import SandboxClient
    calls = []

    async def unexpected_read(*args, **kwargs):
        calls.append(args)
        raise AssertionError("An owner without workspace permission must not enqueue a notes read")

    monkeypatch.setattr(SandboxClient, "execute", unexpected_read)
    monkeypatch.setattr(context_manager, "settings", replace(context_manager.settings, sandbox_enabled=True))
    monkeypatch.setattr(builtins, "settings", replace(builtins.settings, sandbox_enabled=True))
    run_id = new_run(database, tool_allowlist=["workspace_read"])
    agent = worker(database, ScriptedGateway([plan_events()]))
    assert asyncio.run(agent.process_one())
    assert load(database, run_id).state == "waiting_approval"
    assert calls == []
