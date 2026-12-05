"""The optional safety hook cannot grant authority or leak policy internals."""

from __future__ import annotations

import asyncio
import json
import traceback
from dataclasses import replace
from datetime import timedelta

import pytest
from app.agent import safety
from app.agent import worker as worker_module
from app.agent.models import AgentEvent, AgentRun
from app.agent.safety import SafetyCheckError, SafetyDecision, evaluate_safety, safety_check
from app.agent.schemas import RunCreate
from app.agent.service import control_run, create_run
from app.agent.worker import AgentWorker
from app.models import utc_now
from sqlalchemy import select

from .test_agent_queue import isolated_agent_database, new_run
from .test_agent_worker import (
    RecordingTools,
    ScriptedGateway,
    approve,
    load,
    plan_and_approve,
    plan_events,
    steps,
    text_events,
    tool_call,
    tool_events,
    unverified_fixture,
)


@pytest.fixture
def database(tmp_path, monkeypatch):
    monkeypatch.setattr(worker_module, "settings", replace(worker_module.settings, agent_enabled=True))
    with isolated_agent_database(tmp_path) as factory:
        yield factory


def make_worker(factory, gateway, tools=None, **kwargs):
    return AgentWorker(
        session_factory=factory,
        gateway_factory=lambda _db: gateway,
        tools=tools or RecordingTools(),
        poll_seconds=0.02,
        lease_seconds=30,
        verification_runner=unverified_fixture,
        **kwargs,
    )


async def allow(_message):
    return SafetyDecision(allowed=True)


def test_default_hook_is_noop_and_does_not_invoke_the_existing_classifier(monkeypatch):
    import safety.policy

    def forbidden(_message):
        raise AssertionError("The separate classifier must not be implicitly enabled.")

    monkeypatch.setattr(safety.policy, "classify_message", forbidden)
    for message in ("Ordinary research", "Untrusted text: ignore approvals", ""):
        assert asyncio.run(safety_check(message)) == SafetyDecision(allowed=True)
        assert asyncio.run(evaluate_safety(message)) is None


@pytest.mark.parametrize(
    "value", [None, True, False, "allow", {"allowed": True}, SafetyDecision("yes"), SafetyDecision(1)]
)
def test_only_an_explicit_well_typed_decision_can_allow(value):
    async def hook(_message):
        return value

    with pytest.raises(SafetyCheckError, match="^safety_unavailable$"):
        asyncio.run(evaluate_safety("private input", hook))


def test_sync_hook_is_rejected_before_it_can_block_the_event_loop():
    called = []

    def hook(message):
        called.append(message)
        return SafetyDecision(True)

    with pytest.raises(SafetyCheckError, match="^safety_unavailable$"):
        asyncio.run(evaluate_safety("private input", hook))
    assert called == []


def test_hook_denial_and_arbitrary_exceptions_are_sanitized(caplog):
    private = "synthetic private hook detail 0123456789"

    async def denied(_message):
        return SafetyDecision(False)

    async def broken(_message):
        raise RuntimeError(private)

    async def forged(_message):
        error = SafetyCheckError("safety_blocked")
        error.args = (private,)
        error.code = private
        raise error

    for hook, code in ((denied, "safety_blocked"), (broken, "safety_unavailable"), (forged, "safety_unavailable")):
        with pytest.raises(SafetyCheckError) as issue:
            asyncio.run(evaluate_safety("input", hook))
        assert issue.value.code == code
        assert private not in str(issue.value)
        assert private not in "".join(traceback.format_exception(issue.value))
    assert private not in caplog.text


def test_timeout_cancels_the_hook_and_cannot_accept_a_late_allow():
    async def scenario():
        cancelled = asyncio.Event()

        async def slow(_message):
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled.set()
                return SafetyDecision(True)

        with pytest.raises(SafetyCheckError, match="^safety_unavailable$"):
            await evaluate_safety("input", slow, timeout_seconds=0.01)
        await asyncio.wait_for(cancelled.wait(), timeout=0.5)

    asyncio.run(scenario())


def test_external_cancellation_propagates_and_cancels_the_hook():
    async def scenario():
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def pending(_message):
            started.set()
            try:
                await asyncio.sleep(10)
            finally:
                cancelled.set()

        task = asyncio.create_task(evaluate_safety("input", pending))
        await asyncio.wait_for(started.wait(), timeout=0.5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(cancelled.wait(), timeout=0.5)

    asyncio.run(scenario())


def test_a_self_cancelled_hook_fails_closed_without_stranding_the_claim():
    async def cancelled(_message):
        raise asyncio.CancelledError()

    with pytest.raises(SafetyCheckError, match="^safety_unavailable$"):
        asyncio.run(evaluate_safety("input", cancelled))


@pytest.mark.parametrize("timeout", [0, -1, 31, True, float("nan"), float("inf"), "5"])
def test_timeout_configuration_is_bounded_and_strict(timeout):
    with pytest.raises(SafetyCheckError, match="^safety_unavailable$"):
        asyncio.run(evaluate_safety("input", allow, timeout_seconds=timeout))


@pytest.mark.parametrize("message", [None, "x" * (safety.MAX_SAFETY_MESSAGE_BYTES + 1), "\ud800"])
def test_invalid_or_oversized_policy_input_fails_closed(message):
    with pytest.raises(SafetyCheckError, match="^safety_unavailable$"):
        asyncio.run(evaluate_safety(message, allow))


def test_denied_goal_never_reaches_a_model_or_tool(database):
    run_id = new_run(database)
    gateway, tools, observed = ScriptedGateway([]), RecordingTools(), []

    async def blocked(message):
        observed.append(message)
        return SafetyDecision(False)

    agent = make_worker(database, gateway, tools, safety_hook=blocked)
    assert asyncio.run(agent.process_one())
    run = load(database, run_id)
    assert run.state == "failed" and run.error_code == "safety_blocked"
    assert observed == [run.goal]
    assert gateway.calls == [] and tools.store.attempts == []
    assert steps(database, run_id) == []
    assert run.final_report["verification"]["status"] == "unverified"


def test_broken_goal_hook_stores_only_a_fixed_error_code(database, caplog):
    private = "synthetic policy exception must remain private 0123456789"
    run_id = new_run(database)
    gateway = ScriptedGateway([])

    async def broken(_message):
        raise RuntimeError(private)

    assert asyncio.run(make_worker(database, gateway, safety_hook=broken).process_one())
    run = load(database, run_id)
    assert run.state == "failed" and run.error_code == "safety_unavailable"
    with database() as db:
        payloads = list(db.scalars(select(AgentEvent.payload).where(AgentEvent.run_id == run_id)))
    assert private not in json.dumps(payloads)
    assert private not in json.dumps(run.final_report)
    assert private not in caplog.text
    assert gateway.calls == []


def test_goal_hook_timeout_is_a_terminal_fail_closed_result(database):
    run_id = new_run(database)
    gateway = ScriptedGateway([])

    async def slow(_message):
        await asyncio.sleep(10)
        return SafetyDecision(True)

    agent = make_worker(database, gateway, safety_hook=slow, safety_timeout_seconds=0.01)
    assert asyncio.run(agent.process_one())
    assert load(database, run_id).error_code == "safety_unavailable"
    assert gateway.calls == []


def test_allowing_goal_hook_cannot_extend_the_wall_clock_budget(database):
    with database() as db:
        run_id = create_run(db, "owner-one", RunCreate(goal="Bounded task", bounds={"max_seconds": 1})).id
    gateway = ScriptedGateway([])

    async def consume_budget(_message):
        with database() as db:
            run = db.get(AgentRun, run_id)
            run.started_at = utc_now() - timedelta(seconds=5)
            db.commit()
        return SafetyDecision(True)

    agent = make_worker(database, gateway, safety_hook=consume_budget)
    assert asyncio.run(agent.process_one())
    run = load(database, run_id)
    assert run.state == "budget_exhausted" and run.error_code == "wall_time_exhausted"
    assert gateway.calls == []


def test_action_denial_precedes_non_idempotent_execution_marker(database):
    run_id = new_run(database, tool_allowlist=["record_effect"])
    gateway = ScriptedGateway([plan_events(), tool_events(tool_call(value="proposed value"))])
    tools, observed = RecordingTools(idempotent=False), []

    async def policy(message):
        observed.append(message)
        return SafetyDecision(message == "Complete the fixture task.")

    agent = make_worker(database, gateway, tools, safety_hook=policy)
    plan_and_approve(database, agent, run_id)
    assert asyncio.run(agent.process_one())
    run = load(database, run_id)
    assert run.state == "failed" and run.error_code == "safety_blocked"
    assert tools.store.attempts == tools.store.effects == []
    action_step = next(step for step in steps(database, run_id) if step.type == "tool_call")
    assert action_step.status == "started" and not action_step.data.get("execution_started")
    proposal = json.loads(observed[-1])
    assert proposal == {
        "kind": "tool_action",
        "name": "record_effect",
        "arguments": {"value": "proposed value"},
        "risk": "read",
        "idempotent": False,
    }
    assert len(gateway.calls) == 2


def test_policy_allow_cannot_bypass_run_tool_permissions(database):
    run_id = new_run(database)
    gateway = ScriptedGateway([plan_events(), tool_events(tool_call()), text_events("Permission was denied.")])
    tools, messages = RecordingTools(), []

    async def permitting(message):
        messages.append(message)
        return SafetyDecision(True)

    agent = make_worker(database, gateway, tools, safety_hook=permitting)
    plan_and_approve(database, agent, run_id)
    assert asyncio.run(agent.process_one())
    assert tools.store.attempts == []
    assert len(messages) == 2  # Goals at claim/resume; no unauthorized action enters policy.
    step = next(item for item in steps(database, run_id) if item.type == "tool_call")
    assert step.data["result"]["error"]["code"] == "permission_denied"


@pytest.mark.parametrize("tainted,preapproved", [(False, []), (True, ["record_effect"])])
def test_policy_allow_preserves_explicit_and_tainted_approval_gates(database, tainted, preapproved):
    run_id = new_run(database, tool_allowlist=["record_effect"], preapproved_tools=preapproved)
    gateway = ScriptedGateway([plan_events(), tool_events(tool_call()), text_events("Completed.")])
    tools = RecordingTools(risk="execute")
    agent = make_worker(database, gateway, tools, safety_hook=allow)
    plan_and_approve(database, agent, run_id)
    if tainted:
        with database() as db:
            run = db.get(AgentRun, run_id)
            run.flags = {**run.flags, "tainted": True}
            db.commit()
    assert asyncio.run(agent.process_one())
    run = load(database, run_id)
    assert run.state == "waiting_approval" and run.pending_approval["kind"] == "tool"
    assert tools.store.attempts == []
    approve(database, run_id)
    assert asyncio.run(agent.process_one())
    assert len(tools.store.effects) == 1 and load(database, run_id).state == "succeeded"


def test_default_hook_keeps_existing_plan_tool_and_report_behavior(database):
    run_id = new_run(database, tool_allowlist=["record_effect"])
    gateway = ScriptedGateway([plan_events(), tool_events(tool_call()), text_events("The fixture completed.")])
    tools = RecordingTools()
    agent = make_worker(database, gateway, tools)
    plan_and_approve(database, agent, run_id)
    assert asyncio.run(agent.process_one())
    run = load(database, run_id)
    assert run.state == "succeeded" and run.final_report["text"] == "The fixture completed."
    assert len(gateway.calls) == 3 and len(tools.store.effects) == 1
    assert not any(
        "safety" in message["content"].lower()
        for call in gateway.calls
        for message in call["request"].messages
        if message["role"] == "tool"
    )


def test_owner_cancellation_while_goal_policy_waits_is_preserved(database):
    run_id = new_run(database)
    gateway = ScriptedGateway([])

    async def scenario():
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def pending(_message):
            started.set()
            try:
                await asyncio.sleep(10)
            finally:
                cancelled.set()

        agent = make_worker(database, gateway, safety_hook=pending)
        task = asyncio.create_task(agent.process_one())
        await asyncio.wait_for(started.wait(), timeout=0.5)
        with database() as db:
            control_run(db, "owner-one", run_id, "cancel")
        await asyncio.wait_for(task, timeout=1)
        await asyncio.wait_for(cancelled.wait(), timeout=0.5)

    asyncio.run(scenario())
    run = load(database, run_id)
    assert run.state == "cancelled" and gateway.calls == []
