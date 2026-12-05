"""The registry refuses invalid or unapproved actions before a handler runs."""
from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import timedelta
import secrets
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from app.agent.models import AgentRun, AgentStep
from app.agent.queue import claim_next
from app.agent.runtime import ToolError
from app.agent.service import canonical
from app.agent.tools import registry as registry_module
from app.agent.tools.models import AgentToolAudit
from app.agent.tools.policy import action_binding, approval_hash, configure_allowance
from app.agent.tools.registry import RegistryRuntime, ToolRegistry, ToolSpec
from app.gateway.models import ModelProfile
from app.models import utc_now
from .test_agent_queue import isolated_agent_database, new_run


@pytest.fixture
def database(tmp_path):
    with isolated_agent_database(tmp_path) as factory:
        yield factory


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setattr(registry_module, "settings", replace(registry_module.settings, agent_enabled=True))


async def echo_handler(run, arguments, action_id):
    return {"value": arguments["value"]}


def tool_spec(**changes):
    values = {"name": "memory_read", "description": "Return a bounded fixture value.",
        "arguments_schema": {"type": "object", "properties": {"value": {"type": "integer", "minimum": 0}},
                             "required": ["value"], "additionalProperties": False},
        "result_schema": {"type": "object", "properties": {"value": {"type": "integer"}},
                          "required": ["value"], "additionalProperties": False},
        "risk": "read", "permission": "memory:read", "timeout_seconds": 1,
        "idempotent": True, "version": "fixture-v1", "handler": echo_handler}
    values.update(changes)
    return ToolSpec(**values)


def grant(factory, names, permissions):
    with factory() as db:
        configure_allowance(db, "owner-one", names, permissions)
        db.commit()


def ready_action(factory, runtime, *, name="memory_read", arguments=None, tainted=False,
                 preapproved=False, approved=False):
    run_id = new_run(factory, tool_allowlist=[name], preapproved_tools=[name] if preapproved else [])
    claim = claim_next(factory, lease_seconds=300)
    assert claim.run_id == run_id
    with factory() as db:
        run = db.get(AgentRun, run_id)
        run.flags = {**run.flags, "tainted": tainted}
        step = AgentStep(run_id=run_id, sequence=0, type="tool_call", status="started", data={})
        db.add(step)
        db.flush()
        step_id = step.id
        run.next_sequence = 1
        run.checkpoint = {**run.checkpoint, "active_step_id": step_id, "phase": "tools"}
        db.commit()
    action = runtime.prepare(run, {"name": name, "arguments": arguments if arguments is not None else {"value": 7}})
    with factory() as db:
        current = db.get(AgentRun, run_id)
        db.get(AgentStep, step_id).data = {"execution_started": True, "action": action_binding(action)}
        if approved:
            current.checkpoint = {**current.checkpoint, "approved_action_hash": approval_hash(current, action, step_id)}
        db.commit()
        return current, action, step_id


def runtime_for(factory, *specs):
    return RegistryRuntime(ToolRegistry(specs or [tool_spec()]), factory)


@pytest.mark.parametrize("changes", [
    {"name": None}, {"name": "shell;whoami"}, {"name": "../read"}, {"risk": "administrator"},
    {"risk": {}}, {"permission": "*"}, {"timeout_seconds": 0}, {"timeout_seconds": 301},
    {"timeout_seconds": float("nan")}, {"timeout_seconds": True}, {"idempotent": 1},
    {"version": ""}, {"version": "unsafe\x00version"}, {"handler": lambda *args: {}},
])
def test_invalid_tool_metadata_is_rejected(changes):
    with pytest.raises(ValueError, match="invalid_tool_spec"):
        ToolRegistry([tool_spec(**changes)])


def test_duplicate_names_are_rejected_and_input_schemas_are_copied():
    spec = tool_spec()
    with pytest.raises(ValueError, match="duplicate_tool"):
        ToolRegistry([spec, spec])
    registry = ToolRegistry([spec])
    spec.arguments_schema["properties"].clear()
    assert "value" in registry.get("memory_read").arguments_schema["properties"]


@pytest.mark.parametrize("schema", [
    {"$ref": "https://example.invalid/tool-schema.json"},
    {"properties": {"value": {"$ref": "file:///etc/passwd"}}},
    {"$id": "https://example.invalid/base", "$ref": "child"},
    {"$dynamicRef": "#anchor"}, {"$recursiveRef": "#"},
    {"$defs": {"loop": {"$ref": "#/$defs/loop"}}, "$ref": "#/$defs/loop"},
    {"$ref": "#/$defs/missing"}, {"type": "arbitrary-python"},
])
def test_unsafe_schemas_rejected_before_any_reference_fetch(monkeypatch, schema):
    attempted = []

    def no_network(*args, **kwargs):
        attempted.append(True)
        raise AssertionError("Schema validation must never contact the network")

    monkeypatch.setattr("urllib.request.urlopen", no_network)
    for field in ("arguments_schema", "result_schema"):
        with pytest.raises(ValueError, match="invalid_tool_schema"):
            ToolRegistry([tool_spec(**{field: schema})])
    assert attempted == []


def test_finite_local_schema_references_are_supported(database):
    schema = {"type": "object", "$defs": {"count": {"type": "integer", "minimum": 0}},
              "properties": {"value": {"$ref": "#/$defs/count"}}, "required": ["value"], "additionalProperties": False}
    runtime = runtime_for(database, tool_spec(arguments_schema=schema, result_schema=schema))
    run, action, step_id = ready_action(database, runtime)
    assert asyncio.run(runtime.execute(run, action, step_id)) == {"value": 7}


@pytest.mark.parametrize("arguments", [None, "{\"value\": 1}", [], {}, {"value": -1}, {"value": 1.5},
    {"value": True}, {"value": 1, "command": "curl example.invalid"}, {"value": float("inf")}, {1: 3}])
def test_argument_validation_never_invokes_a_handler(database, arguments):
    called = []

    async def handler(*args):
        called.append(True)
        return {"value": 1}

    runtime = runtime_for(database, tool_spec(handler=handler))
    run_id = new_run(database, tool_allowlist=["memory_read"])
    with database() as db:
        run = db.get(AgentRun, run_id)
    with pytest.raises(ToolError, match="invalid_arguments"):
        runtime.prepare(run, {"name": "memory_read", "arguments": arguments})
    assert called == []


def test_unknown_tool_and_oversized_or_deep_arguments_are_structured_errors(database):
    runtime = runtime_for(database)
    run_id = new_run(database, tool_allowlist=["memory_read"])
    with database() as db:
        run = db.get(AgentRun, run_id)
    with pytest.raises(ToolError, match="unknown_tool"):
        runtime.prepare(run, {"name": "host_shell", "arguments": {"command": "id"}})
    nested = {"value": 1}
    for _ in range(35):
        nested = {"value": nested}
    for arguments in ({"value": "x" * 1_048_577}, nested, {"value": [0] * 32_769}, {"value": "\x00"}):
        with pytest.raises(ToolError, match="invalid_arguments"):
            runtime.prepare(run, {"name": "memory_read", "arguments": arguments})


def test_normalization_is_validated_and_the_normalized_action_is_bound(database):
    runtime = runtime_for(database, tool_spec(normalize_arguments=lambda args: {"value": args["value"] // 10 * 10}))
    run, action, step_id = ready_action(database, runtime, arguments={"value": 17})
    assert action.arguments == {"value": 10}
    assert asyncio.run(runtime.execute(run, action, step_id)) == {"value": 10}
    invalid = runtime_for(database, tool_spec(normalize_arguments=lambda args: {"shell": "forbidden"}))
    with pytest.raises(ToolError, match="invalid_arguments"):
        invalid.prepare(run, {"name": "memory_read", "arguments": {"value": 1}})


def test_feature_flag_disables_catalog_definitions_preparation_and_execution(database, monkeypatch):
    runtime = runtime_for(database)
    run, action, step_id = ready_action(database, runtime)
    monkeypatch.setattr(registry_module, "settings", replace(registry_module.settings, agent_enabled=False))
    assert runtime.catalog("owner-one") == []
    assert runtime.definitions(run) == []
    with pytest.raises(ToolError, match="tool_unavailable"):
        runtime.prepare(run, {"name": "memory_read", "arguments": {"value": 1}})
    with pytest.raises(ToolError, match="tool_unavailable"):
        asyncio.run(runtime.execute(run, action, step_id))


def test_local_availability_can_disable_a_tool_without_invoking_it(database):
    runtime = runtime_for(database, tool_spec(available=lambda: False))
    run_id = new_run(database, tool_allowlist=["memory_read"])
    with database() as db:
        run = db.get(AgentRun, run_id)
    assert runtime.catalog("owner-one")[0]["available"] is False
    assert runtime.definitions(run) == []
    with pytest.raises(ToolError, match="tool_unavailable"):
        runtime.prepare(run, {"name": "memory_read", "arguments": {"value": 1}})


@pytest.mark.parametrize("mutate", ["owner", "lease", "expiry", "state", "step", "step_status", "started", "checkpoint", "arguments", "risk", "policy"])
def test_execution_rechecks_owner_lease_step_and_exact_action(database, mutate):
    called = []

    async def handler(*args):
        called.append(True)
        return {"value": 1}

    runtime = runtime_for(database, tool_spec(handler=handler))
    run, action, step_id = ready_action(database, runtime)
    if mutate == "owner":
        run = SimpleNamespace(id=run.id, user_id="owner-two", lease_token=run.lease_token)
    elif mutate == "lease":
        run = SimpleNamespace(id=run.id, user_id=run.user_id, lease_token="stale-claim")
    elif mutate == "step":
        step_id = "unrelated-action"
    elif mutate == "arguments":
        action.arguments["value"] = 99
    elif mutate == "risk":
        action = replace(action, risk="execute")
    elif mutate == "policy":
        action = replace(action, policy_hash="0" * 64)
    else:
        with database() as db:
            current = db.get(AgentRun, run.id)
            step = db.get(AgentStep, step_id)
            if mutate == "expiry":
                current.lease_expires_at = utc_now() - timedelta(seconds=1)
            elif mutate == "state":
                current.state = "paused"
            elif mutate == "step_status":
                step.status = "completed"
            elif mutate == "started":
                step.data = {**step.data, "execution_started": False}
            elif mutate == "checkpoint":
                current.checkpoint = {**current.checkpoint, "active_step_id": "other-step"}
            db.commit()
    with pytest.raises(ToolError, match="permission_denied"):
        asyncio.run(runtime.execute(run, action, step_id))
    assert called == []
    with database() as db:
        if mutate == "owner":
            assert db.scalars(select(AgentToolAudit)).all() == []
        else:
            assert db.scalars(select(AgentToolAudit)).all()[-1].outcome == "execution_refused"


@pytest.mark.parametrize("result", [None, [], {}, {"value": "wrong"}, {"value": 1, "command": "extra"},
    {"value": float("nan")}, {"value": "x" * 1_048_577}])
def test_result_schema_and_json_bounds_fail_closed(database, result):
    async def handler(*args):
        return result

    runtime = runtime_for(database, tool_spec(handler=handler))
    run, action, step_id = ready_action(database, runtime)
    with pytest.raises(ToolError, match="invalid_result"):
        asyncio.run(runtime.execute(run, action, step_id))
    with database() as db:
        assert db.scalars(select(AgentToolAudit)).all()[-1].outcome == "invalid_result"


def test_tool_timeout_cancels_handler_and_records_only_metadata(database):
    stopped = []

    async def handler(*args):
        try:
            await asyncio.Event().wait()
        finally:
            stopped.append(True)

    runtime = runtime_for(database, tool_spec(handler=handler, timeout_seconds=0.01))
    run, action, step_id = ready_action(database, runtime)
    with pytest.raises(ToolError, match="tool_timeout"):
        asyncio.run(runtime.execute(run, action, step_id))
    assert stopped == [True]
    with database() as db:
        assert db.scalars(select(AgentToolAudit)).all()[-1].outcome == "tool_timeout"


def test_credentials_in_arguments_outputs_errors_and_audits(database, monkeypatch):
    secret = secrets.token_urlsafe(36)
    monkeypatch.setenv("MEDHA_REGISTRY_FIXTURE_CREDENTIAL", secret)
    with database() as db:
        db.add(ModelProfile(id="registry-fixture", provider="openai_compat", base_url="http://localhost:11434/v1",
                            model="fixture", api_key_env="MEDHA_REGISTRY_FIXTURE_CREDENTIAL"))
        db.commit()
    string_schema = {"type": "object", "properties": {"value": {"type": "string"}},
                     "required": ["value"], "additionalProperties": False}

    async def handler(*args):
        return {"value": secret}

    runtime = runtime_for(database, tool_spec(arguments_schema=string_schema, result_schema=string_schema, handler=handler))
    run, action, step_id = ready_action(database, runtime, arguments={"value": "harmless"})
    with pytest.raises(ToolError, match="invalid_arguments") as error:
        runtime.prepare(run, {"name": "memory_read", "arguments": {"value": secret}})
    assert secret not in str(error.value)
    output = asyncio.run(runtime.execute(run, action, step_id))
    assert secret not in canonical(output)
    assert "REDACTED" in output["value"]

    async def failing(*args):
        raise ValueError(secret)

    failure_runtime = runtime_for(database, tool_spec(arguments_schema=string_schema, result_schema=string_schema, handler=failing))
    with pytest.raises(ToolError, match="tool_failed") as error:
        asyncio.run(failure_runtime.execute(run, action, step_id))
    assert secret not in str(error.value)
    with database() as db:
        records = [{column.name: getattr(row, column.name) for column in row.__table__.columns}
                   for row in db.scalars(select(AgentToolAudit))]
        assert secret not in repr(records)
        assert all("arguments" not in row and "result" not in row for row in records)


def test_audit_uses_the_caller_transaction_and_unknown_names_are_not_persisted(database):
    runtime = runtime_for(database)
    run, action, step_id = ready_action(database, runtime)
    private = secrets.token_urlsafe(24)
    with database() as db:
        runtime.audit(db, run, step_id, private, {"value": private}, "invalid_arguments")
        db.flush()
        row = db.scalar(select(AgentToolAudit))
        assert row.tool_name == "unknown_tool"
        assert private not in repr(row.__dict__)
        assert len(row.argument_hash) == 64
        db.rollback()
    with database() as db:
        assert db.scalars(select(AgentToolAudit)).all() == []


def test_cancellation_callback_retains_claim_scope(database):
    seen = []

    async def cancel(*args):
        seen.append(args)

    runtime = RegistryRuntime(ToolRegistry([tool_spec()]), database, cancel_callback=cancel)
    asyncio.run(runtime.cancel_claim("run-id", "claim-id"))
    asyncio.run(runtime.cancel("run-id"))
    assert seen == [("run-id", "claim-id"), ("run-id",)]
