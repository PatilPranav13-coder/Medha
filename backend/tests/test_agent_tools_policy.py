"""Independent grants, taint, exact approval and operator-only changes."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import importlib.util
import io
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

from alembic.migration import MigrationContext
from alembic.operations import Operations
import pytest
from sqlalchemy import inspect, select

from app.agent.models import AgentRun
from app.agent.runtime import PreparedAction, ToolError
from app.agent.service import content_hash
from app.agent.tools.configure import main as configure_main
from app.agent.tools.models import AgentToolAllowance, AgentToolAudit
from app.agent.tools.policy import (
    SAFE_PERMISSIONS, SAFE_TOOL_NAMES, approval_binding, approval_hash,
    approval_required, configure_allowance, owner_policy,
)
from app.agent.tools.registry import ToolRegistry
from .test_agent_queue import new_run
from .test_agent_tools_registry import (
    database as registry_database, enabled as registry_enabled, grant, ready_action, runtime_for, tool_spec,
)

database = registry_database
enabled = registry_enabled


def test_default_policy_contains_only_the_eight_local_tools(database):
    with database() as db:
        policy = owner_policy(db, "owner-one")
        assert policy.tool_names == frozenset({"context_fetch", "project_search", "evidence_search", "memory_read",
                                              "csv_summary", "linear_regression", "brayton_sweep", "decay_ode"})
        assert policy.permissions == SAFE_PERMISSIONS
        assert policy.revision == 0


def test_explicit_empty_owner_policy_revokes_defaults_and_does_not_affect_another_owner(database):
    runtime = runtime_for(database)
    run_id = new_run(database, tool_allowlist=["memory_read"])
    with database() as db:
        run = db.get(AgentRun, run_id)
    assert runtime.catalog("owner-one")[0]["available"] is True
    assert len(runtime.definitions(run)) == 1
    grant(database, [], [])
    assert runtime.catalog("owner-one")[0]["available"] is False
    assert runtime.catalog("owner-two")[0]["available"] is True
    assert runtime.definitions(run) == []
    with pytest.raises(ToolError, match="permission_denied"):
        runtime.prepare(run, {"name": "memory_read", "arguments": {"value": 1}})


@pytest.mark.parametrize("names,permissions,run_names", [
    ([], ["memory:read"], ["memory_read"]),
    (["memory_read"], [], ["memory_read"]),
    (["memory_read"], ["memory:read"], []),
    (["memory_read"], ["memory:write"], ["memory_read"]),
])
def test_owner_name_permission_and_run_name_are_all_required(database, names, permissions, run_names):
    runtime = runtime_for(database)
    grant(database, names, permissions)
    run_id = new_run(database, tool_allowlist=run_names)
    with database() as db:
        run = db.get(AgentRun, run_id)
    assert runtime.definitions(run) == []
    with pytest.raises(ToolError, match="permission_denied"):
        runtime.prepare(run, {"name": "memory_read", "arguments": {"value": 1}})


def test_detached_or_forged_run_flags_cannot_expand_real_grants(database):
    runtime = runtime_for(database)
    run_id = new_run(database)
    forged = SimpleNamespace(id=run_id, user_id="owner-one", flags={"tool_allowlist": ["memory_read"]})
    assert runtime.definitions(forged) == []
    with pytest.raises(ToolError, match="permission_denied"):
        runtime.prepare(forged, {"name": "memory_read", "arguments": {"value": 1}})
    foreign = SimpleNamespace(id=run_id, user_id="owner-two")
    assert runtime.definitions(foreign) == []
    with pytest.raises(ToolError, match="permission_denied"):
        runtime.prepare(foreign, {"name": "memory_read", "arguments": {"value": 1}})


@pytest.mark.parametrize("risk", ["read", "write", "execute", "network"])
@pytest.mark.parametrize("tainted", [False, True])
@pytest.mark.parametrize("preapproved", [False, True])
def test_runtime_independently_enforces_the_risk_and_taint_approval_matrix(database, risk, tainted, preapproved):
    runtime = runtime_for(database, tool_spec(risk=risk))
    run, action, step_id = ready_action(database, runtime, tainted=tainted, preapproved=preapproved)
    expected = (tainted and risk in {"write", "execute", "network"}) or (risk in {"execute", "network"} and not preapproved)
    assert approval_required(run, action) is expected
    if expected:
        with pytest.raises(ToolError, match="permission_denied"):
            asyncio.run(runtime.execute(run, action, step_id))
        with database() as db:
            current = db.get(AgentRun, run.id)
            current.checkpoint = {**current.checkpoint, "approved_action_hash": approval_hash(current, action, step_id)}
            db.commit()
        assert asyncio.run(runtime.execute(run, action, step_id)) == {"value": 7}
        with database() as db:
            dispatch = db.scalar(select(AgentToolAudit).where(AgentToolAudit.outcome == "dispatch"))
            assert dispatch.approved_by == "owner-one"
    else:
        assert asyncio.run(runtime.execute(run, action, step_id)) == {"value": 7}


def test_legacy_approval_binding_is_unchanged_when_no_policy_hash_exists(database):
    run_id = new_run(database, tool_allowlist=["memory_read"])
    with database() as db:
        run = db.get(AgentRun, run_id)
    action = PreparedAction("memory_read", {"value": 1}, risk="read", idempotent=True)
    expected = {"run_id": run.id, "step_id": "step", "kind": "tool",
                "action": {"name": "memory_read", "arguments": {"value": 1}, "risk": "read", "idempotent": True},
                "tainted": False, "criteria_hash": content_hash(run.acceptance_criteria)}
    assert approval_binding(run, action, "step") == expected
    assert approval_hash(run, action, "step") == content_hash(expected)


@pytest.mark.parametrize("changed", ["arguments", "criteria", "taint", "run_allowlist", "preapproval", "policy_revision", "version", "step"])
def test_old_approval_does_not_authorize_a_changed_action_or_policy(database, changed):
    spec = tool_spec(risk="execute")
    runtime = runtime_for(database, spec)
    run, action, step_id = ready_action(database, runtime, approved=True)
    if changed == "arguments":
        action = replace(action, arguments={"value": 9})
    elif changed == "step":
        step_id = "a-different-action"
    elif changed == "policy_revision":
        grant(database, list(SAFE_TOOL_NAMES), list(SAFE_PERMISSIONS))
    elif changed == "version":
        runtime = runtime_for(database, replace(spec, version="fixture-v2"))
    else:
        with database() as db:
            current = db.get(AgentRun, run.id)
            if changed == "criteria":
                current.acceptance_criteria = [{"description": "Changed acceptance boundary", "verifier": "schema_check", "arguments": {}}]
            elif changed == "taint":
                current.flags = {**current.flags, "tainted": True}
            elif changed == "run_allowlist":
                current.flags = {**current.flags, "tool_allowlist": ["memory_read", "context_fetch"]}
            elif changed == "preapproval":
                current.flags = {**current.flags, "preapproved_tools": ["memory_read"]}
            db.commit()
    with pytest.raises(ToolError, match="permission_denied"):
        asyncio.run(runtime.execute(run, action, step_id))


def test_cross_run_approval_reuse_is_denied(database):
    runtime = runtime_for(database, tool_spec(risk="network"))
    first, first_action, first_step = ready_action(database, runtime, approved=True)
    second, second_action, second_step = ready_action(database, runtime)
    with database() as db:
        current = db.get(AgentRun, second.id)
        current.checkpoint = {**current.checkpoint, "approved_action_hash": approval_hash(first, first_action, first_step)}
        db.commit()
    with pytest.raises(ToolError, match="permission_denied"):
        asyncio.run(runtime.execute(second, second_action, second_step))


@pytest.mark.parametrize("tool_names,permissions", [
    (["*"], ["memory:read"]), (["memory_read"], ["*"]), (["../../read"], []),
    ([None], []), ("memory_read", []), ([], "memory:read"),
])
def test_operator_grants_are_bounded_exact_names(database, tool_names, permissions):
    with database() as db:
        with pytest.raises(ValueError, match="invalid_tool_allowance"):
            configure_allowance(db, "owner-one", tool_names, permissions)
        db.rollback()
        assert db.get(AgentToolAllowance, "owner-one") is None


def test_grant_transaction_can_rollback_and_unknown_owner_never_creates_a_row(database):
    with database() as db:
        configure_allowance(db, "owner-one", [], [])
        db.rollback()
        assert owner_policy(db, "owner-one").revision == 0
        with pytest.raises(ValueError, match="unknown_user"):
            configure_allowance(db, "missing-owner", ["memory_read"], ["memory:read"])
        db.rollback()
        with pytest.raises(ToolError, match="permission_denied"):
            owner_policy(db, "missing-owner")


def test_corrupted_owner_or_run_grants_fail_closed(database):
    runtime = runtime_for(database)
    run_id = new_run(database, tool_allowlist=["memory_read"])
    with database() as db:
        db.add(AgentToolAllowance(user_id="owner-one", tool_names="*", permissions=["memory:read"], revision=1))
        db.commit()
        with pytest.raises(ToolError, match="permission_denied"):
            owner_policy(db, "owner-one")
        row = db.get(AgentToolAllowance, "owner-one")
        row.tool_names = ["memory_read"]
        run = db.get(AgentRun, run_id)
        run.flags = {**run.flags, "tainted": "false"}
        db.commit()
    with pytest.raises(ToolError, match="permission_denied"):
        runtime.prepare(run, {"name": "memory_read", "arguments": {"value": 1}})


def test_competing_operator_updates_serialize_policy_revisions(database):
    barrier = Barrier(6)

    def update_policy(index):
        barrier.wait()
        with database() as db:
            row = configure_allowance(db, "owner-one", ["memory_read"] if index % 2 else [], ["memory:read"])
            revision = row.revision
            db.commit()
            return revision

    with ThreadPoolExecutor(max_workers=6) as executor:
        revisions = list(executor.map(update_policy, range(6)))
    assert sorted(revisions) == [1, 2, 3, 4, 5, 6]
    with database() as db:
        assert owner_policy(db, "owner-one").revision == 6


def test_operator_cli_has_explicit_replace_deny_and_read_only_show(database, capsys):
    registry = ToolRegistry([tool_spec(), tool_spec(name="memory_write", risk="write", permission="memory:write")])
    assert configure_main(["--user-id", "owner-one", "--tool", "memory_write", "--permission", "memory:write"],
                          session_factory=database, registry=registry) == 0
    with database() as db:
        policy = owner_policy(db, "owner-one")
        assert policy.tool_names == frozenset({"memory_write"})
        assert policy.permissions == frozenset({"memory:write"})
        assert policy.revision == 1
    assert configure_main(["--user-id", "owner-one", "--show"], session_factory=database, registry=registry) == 0
    with database() as db:
        assert owner_policy(db, "owner-one").revision == 1
    assert configure_main(["--user-id", "owner-one", "--deny-all"], session_factory=database, registry=registry) == 0
    with database() as db:
        assert owner_policy(db, "owner-one").tool_names == frozenset()
        assert owner_policy(db, "owner-one").revision == 2
    assert "memory_write" in capsys.readouterr().out


@pytest.mark.parametrize("arguments", [[], ["--show", "--deny-all"], ["--deny-all", "--tool", "memory_read"]])
def test_operator_cli_refuses_ambiguous_or_accidental_changes(database, arguments):
    with pytest.raises(SystemExit) as error:
        configure_main(["--user-id", "owner-one", *arguments], session_factory=database, registry=ToolRegistry([tool_spec()]))
    assert error.value.code == 2
    with database() as db:
        assert owner_policy(db, "owner-one").revision == 0


def test_operator_cli_rejects_unknown_names_without_modifying_grants(database, capsys):
    registry = ToolRegistry([tool_spec()])
    assert configure_main(["--user-id", "owner-one", "--tool", "host_shell", "--permission", "memory:read"],
                          session_factory=database, registry=registry) == 1
    assert configure_main(["--user-id", "owner-one", "--tool", "memory_read", "--permission", "root:all"],
                          session_factory=database, registry=registry) == 1
    with database() as db:
        assert owner_policy(db, "owner-one").revision == 0
    assert "root:all" not in capsys.readouterr().out


def test_migration_0012_roundtrips_on_sqlite_and_compiles_for_postgresql(database):
    path = Path(__file__).parents[1] / "alembic" / "versions" / "0012_agent_tools.py"
    spec = importlib.util.spec_from_file_location("agent_tools_migration", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    with database() as db:
        engine = db.bind
    with engine.begin() as connection:
        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()
            assert "agent_tool_audits" not in inspect(connection).get_table_names()
            migration.upgrade()
            assert {"agent_tool_allowances", "agent_tool_audits"} <= set(inspect(connection).get_table_names())
            assert {column["name"] for column in inspect(connection).get_columns("agent_tool_audits")} == {
                "id", "user_id", "run_id", "step_id", "tool_name", "argument_hash", "action_hash",
                "policy_hash", "outcome", "approved_by", "created_at"}
    output = io.StringIO()
    context = MigrationContext.configure(dialect_name="postgresql", opts={"as_sql": True, "output_buffer": output})
    with Operations.context(context):
        migration.upgrade()
    sql = output.getvalue()
    assert "CREATE TABLE agent_tool_allowances" in sql
    assert "CREATE TABLE agent_tool_audits" in sql
    assert "REFERENCES agent_steps (id) ON DELETE CASCADE" in sql
