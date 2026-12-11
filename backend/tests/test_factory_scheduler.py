"""Durability and trust-boundary checks for the asynchronous App Factory scheduler."""
import asyncio
from datetime import timedelta

import pytest
from sqlalchemy import select, update

from app.db import SessionLocal
from app.factory import engine
from app.factory.graph import validate_plan, validated_patch
from app.factory.models import FactoryAttempt, FactoryRun
from app.models import utc_now


def spec(key, deps=(), priority=0):
    return {"id": key, "role": "backend", "description": f"Implement {key}", "dependencies": list(deps),
            "paths": [f"src/{key}.py"], "acceptance": [f"{key} works"], "priority": priority}


def plan(*tasks):
    return {"prd": "A calculation service", "features": ["calculate"], "stack": ["Python"],
            "architecture": "API and static frontend", "tasks": list(tasks), "usage": {"tokens": 3}}


async def planner(_payload):
    return plan(spec("store"), spec("web"), spec("join", ("store", "web")))


async def specialist(payload):
    return {"summary": payload["task"]["description"], "issues": [], "usage": {"tokens": 4},
            "files": {name: "# test fixture\n" for name in payload["task"]["paths"]}}


async def verifier(payload):
    return {"passed": True, "checks": [{"name": "startup", "status": "passed"}],
            "builds": [{"platform": p, "status": "passed"} for p in payload["platforms"]]}


@pytest.fixture
def new(signed_in):
    project_id = signed_in.post("/api/projects", json={"name": "Factory test"}).json()["id"]
    owner = signed_in.get("/api/auth/me").json()["id"]
    with SessionLocal() as db:
        return engine.create_run(db, project_id, owner, "Make a calculation service", ["web"], 2, 5000).id


def state(rid):
    with SessionLocal() as db:
        return engine.view(db, db.get(FactoryRun, rid))


def command(rid, action, **kwargs):
    with SessionLocal() as db:
        engine.control(db, db.get(FactoryRun, rid), action, **kwargs)


def wave(p=planner, s=specialist, v=verifier, **kwargs):
    return asyncio.run(engine.run_once(SessionLocal, p, s, v, **kwargs))


def approve(rid):
    assert wave(phases={"plan"})
    assert state(rid)["status"] == "awaiting_approval"
    command(rid, "approve")


def test_real_parallelism_separate_snapshots_phase_and_source_gates(new):
    started = []
    gate = asyncio.Event()

    async def simultaneous(payload):
        started.append((payload["agent_id"], payload["task"]["id"]))
        payload["plan"]["features"].append(payload["agent_id"])
        if len(started) == 2:
            gate.set()
        await asyncio.wait_for(gate.wait(), 1)
        assert len(payload["plan"]["features"]) == 2
        return await specialist(payload)

    assert not wave(phases={"verify"})
    approve(new)
    assert wave(s=simultaneous, phases={"task"})
    assert {name for _, name in started} == {"store", "web"}
    assert len({agent for agent, _ in started}) == 2
    assert wave(phases={"task"})  # dependent specialist
    assert wave(phases={"task"})  # integrate independent patches
    assert state(new)["status"] == "verifying"
    assert not wave(phases={"plan", "task"})

    async def missing_build(_):
        return {"passed": True, "checks": [{"status": "passed"}], "builds": []}

    assert wave(v=missing_build, phases={"verify"})
    assert state(new)["status"] == "blocked"
    command(new, "retry")
    assert wave() and wave()
    final = state(new)
    assert final["status"] == "completed" and final["tokens_used"] == 15
    assert final["tokens_reserved"] == final["unconfirmed_tokens"] == 0
    assert sorted(final["files"]) == ["src/join.py", "src/store.py", "src/web.py"]
    assert all(len(t["workspace_hash"]) == 64 for t in final["tasks"])
    assert {e["event_type"] for e in final["events"]} >= {
        "task_assigned", "task_started", "task_completed", "artifact_created", "integration_requested"}


def test_lease_fencing_after_restart_preserves_work_and_bounds_cost(new):
    # Crash after dispatch but before the first specialist replies.
    approve(new)
    run_id, token = engine._claim(SessionLocal, {"task"}, 30)
    abandoned, completed = engine._prepare(SessionLocal, run_id, token)
    result = asyncio.run(specialist(completed.payload))
    engine._finish(SessionLocal, completed, result, None, result["usage"])
    assert not wave(phases={"task"})
    with SessionLocal() as db:
        db.execute(update(FactoryRun).where(FactoryRun.id == new).values(lease_until=utc_now() - timedelta(seconds=1)))
        db.commit()
    assert wave(phases={"task"})
    stale = asyncio.run(specialist(abandoned.payload))
    stale["files"] = {p: "unpublished replacement" for p in stale["files"]}
    engine._finish(SessionLocal, abandoned, stale, None, stale["usage"])
    restored = state(new)
    assert restored["unconfirmed_tokens"] == abandoned.payload["max_call_tokens"]
    assert restored["tokens_reserved"] == 0
    assert "unpublished replacement" not in str(restored["tasks"])
    tasks = {t["id"]: t for t in restored["tasks"]}
    assert tasks[completed.task_key]["attempts"] == 1 and tasks[abandoned.task_key]["attempts"] == 2


def test_cancel_releases_worker_and_never_publishes_stale_output(new):
    approve(new)
    rid, token = engine._claim(SessionLocal, {"task"}, 30)
    work = engine._prepare(SessionLocal, rid, token)
    command(new, "stop_task", task_id=work[0].task_key)
    for d in work:
        out = asyncio.run(specialist(d.payload))
        engine._finish(SessionLocal, d, out, None, out["usage"])
    assert state(new)["tasks"][0]["status"] != "running"
    command(new, "cancel")
    assert not wave()
    assert state(new)["status"] == "cancelled" and state(new)["tokens_reserved"] == 0
    with SessionLocal() as db:
        attempts = list(db.scalars(select(FactoryAttempt).where(FactoryAttempt.run_id == new)))
        assert {a.status for a in attempts} == {"completed", "cancelled"}


def test_plan_revision_keeps_unchanged_dependency_closures_and_reassigns_changed_tasks(new):
    approve(new)
    while wave():
        pass
    original = {t["id"]: t for t in state(new)["tasks"]}
    command(new, "revise", instruction="Add labels", platforms=["web", "android"])

    invalidated = state(new)
    assert invalidated["files"] == {} and invalidated["verification"] == {}
    async def revised(payload):
        assert payload["previous_verification"]["passed"] is True
        assert payload["previous_plan"]["prd"]
        assert payload["platforms"] == ["web", "android"]
        return plan(spec("store"), {**spec("web"), "description": "Add labels to dashboard"}, spec("join", ("store", "web")))

    assert wave(p=revised)
    current = {t["id"]: t for t in state(new)["tasks"]}
    assert current["store"]["agent_id"] == original["store"]["agent_id"]
    assert current["web"]["status"] == current["join"]["status"] == "pending"
    command(new, "approve")

    async def inspect_base(payload):
        assert payload["workspace"] == {"src/web.py": "# test fixture\n"}
        assert payload["base_hash"] == original["web"]["workspace_hash"]
        return await specialist(payload)

    assert wave(s=inspect_base)


def test_revision_regenerates_equal_tasks_when_shared_contract_changes(new):
    def temperature_plan(unit):
        return {**plan(spec("store"), spec("web", ("store",))),
                "architecture": f"Store and display temperatures in {unit}."}

    async def initial(_):
        return temperature_plan("Celsius")

    async def revised(_):
        return temperature_plan("kelvin")

    async def implement(payload):
        result = await specialist(payload)
        result["files"] = {path: payload["plan"]["architecture"] for path in result["files"]}
        return result

    assert wave(p=initial)
    command(new, "approve")
    while wave(s=implement):
        pass
    assert all("Celsius" in content for content in state(new)["files"].values())

    command(new, "revise", instruction="Use kelvin for all temperatures.")
    assert wave(p=revised)
    assert {t["status"] for t in state(new)["tasks"]} == {"pending"}
    command(new, "approve")
    while wave(s=implement):
        pass
    final = state(new)
    assert final["status"] == "completed"
    assert final["files"] and all("kelvin" in content for content in final["files"].values())


def test_failed_task_retries_independently_and_blocks_only_dependants(new):
    approve(new)

    async def failing(payload):
        if payload["task"]["id"] == "store":
            raise ValueError("sensitive provider input")
        return await specialist(payload)

    while wave(s=failing):
        pass
    snapshot = state(new)
    tasks = {t["id"]: t for t in snapshot["tasks"]}
    assert tasks["store"]["attempts"] == 3
    assert tasks["web"]["status"] == "completed"
    assert tasks["join"]["status"] == "blocked"
    assert "sensitive provider input" not in str(snapshot)
    command(new, "retry", task_id="store")
    while wave():
        pass
    assert state(new)["status"] == "completed"


def test_failed_verification_routes_evidence_back_to_planner(new):
    approve(new)
    while wave(phases={"task"}):
        pass

    async def failed(_):
        return {"passed": False, "checks": [{"name": "tests", "status": "failed"}], "builds": []}

    assert wave(v=failed, phases={"verify"})
    assert state(new)["status"] == "queued"

    async def repair(payload):
        assert payload["previous_verification"]["checks"][0]["name"] == "tests"
        return {**await planner(payload), "repair_tasks": ["web"]}

    assert wave(p=repair, phases={"plan"})
    tasks = {t["id"]: t for t in state(new)["tasks"]}
    assert tasks["store"]["status"] == "completed"
    assert tasks["web"]["status"] == tasks["join"]["status"] == "pending"


def test_plan_paths_dag_and_patch_ownership():
    for specs in ([spec("a", ["b"]), spec("b", ["a"])], [spec("a", ["missing"])],
                  [spec("x"), {**spec("y"), "paths": ["SRC/X.PY"]}], [{**spec("x"), "paths": ["../outside"]}]):
        with pytest.raises(ValueError):
            validate_plan(plan(*specs))
    with pytest.raises(ValueError):
        validated_patch(spec("x"), {"summary": "test", "files": {"src/y.py": "override"}})


def test_concurrent_dispatchers_claim_once_and_stop_one_live_callback(new):
    approve(new)

    async def exercise():
        both_running = asyncio.Event()
        calls = set()
        stopped = asyncio.Event()

        async def worker(payload):
            calls.add(payload["task"]["id"])
            if len(calls) == 2:
                both_running.set()
            await both_running.wait()
            if payload["task"]["id"] == "store":
                try:
                    await asyncio.sleep(5)
                finally:
                    stopped.set()
            return await specialist(payload)

        active = asyncio.create_task(engine.run_once(SessionLocal, planner, worker, verifier, lease_seconds=1))
        await asyncio.wait_for(both_running.wait(), 2)
        assert not await engine.run_once(SessionLocal, planner, worker, verifier)
        command(new, "stop_task", task_id="store")
        await asyncio.wait_for(active, 3)
        assert calls == {"store", "web"} and stopped.is_set()

    asyncio.run(exercise())
    tasks = {t["id"]: t for t in state(new)["tasks"]}
    assert tasks["store"]["status"] == "cancelled" and not tasks["store"]["result"]
    assert tasks["web"]["status"] == "completed"


def test_timeout_and_overbudget_results_cannot_publish_outputs(new):
    approve(new)

    async def slow(payload):
        if payload["task"]["id"] == "store":
            await asyncio.sleep(1)
        result = await specialist(payload)
        result["usage"]["tokens"] = payload["max_call_tokens"] + 1
        return result

    assert wave(s=slow, timeout_seconds=0.03)
    snapshot = state(new)
    tasks = {t["id"]: t for t in snapshot["tasks"]}
    assert tasks["store"]["error"] == "task_timeout" and tasks["web"]["error"] == "token_budget_exceeded"
    assert all(not t["result"] for t in tasks.values())
    assert snapshot["tokens_reserved"] == 0 and snapshot["unconfirmed_tokens"] > 0


def test_invalid_plan_corrected_after_restart_and_charged_once_per_call(new, monkeypatch):
    from app.factory import model_io, planning
    from .test_factory_specialists import webplan

    seen = []
    async def response(payload, messages, _routing):
        seen.append((payload.get("feedback"), messages[-1]["content"]))
        result = webplan()
        if len(seen) == 1:
            result["tasks"][0]["acceptance"] = "private sentence"
            result["private-field-never-log"] = True
        return result, {"tokens": 60}

    monkeypatch.setattr(model_io, "complete_json", response)
    assert wave(p=planning.plan)
    first = state(new)
    assert first["status"] == "queued" and not first["tasks"]
    assert first["tokens_used"] == 60 and first["tokens_reserved"] == 0
    assert "private sentence" not in str(first) and "private-field-never-log" not in str(first)
    assert wave(p=planning.plan)
    second = state(new)
    assert second["status"] == "awaiting_approval" and second["tokens_used"] == 120
    assert "tasks.0.acceptance (list_type)" in seen[1][0] and seen[1][0] in seen[1][1]
    assert not wave()  # The owner still has to approve the corrected plan.


def test_failed_revision_cannot_start_tasks_from_the_old_plan(new):
    from app.factory.planning import PlanCorrection

    approve(new)
    command(new, "stop_task", task_id="store")
    command(new, "revise", instruction="Change the product requirements.")

    async def invalid(_):
        raise PlanCorrection("Return a complete JSON object.", {"tokens": 3})

    assert wave(p=invalid) and wave(p=invalid)
    assert state(new)["status"] == "failed" and not wave(p=invalid)
    with pytest.raises(ValueError, match="retry_plan_first"):
        command(new, "retry", task_id="store")
    assert state(new)["status"] == "failed" and not wave(phases={"task"})
    command(new, "retry")
    assert wave(p=planner)
    assert state(new)["status"] == "awaiting_approval"


def test_request_for_owner_input_does_not_repeat_model_calls(new):
    from app.factory.specialists import SpecialistBlocked

    approve(new)
    async def needs_input(data):
        if data["task"]["id"] == "store":
            raise SpecialistBlocked(["Choose the required storage format."])
        return await specialist(data)
    while wave(s=needs_input):
        pass
    snapshot = state(new)
    tasks = {row["id"]: row for row in snapshot["tasks"]}
    assert tasks["store"]["attempts"] == 1 and tasks["store"]["status"] == "failed"
    assert tasks["web"]["status"] == "completed" and snapshot["status"] == "blocked"
    assert tasks["store"]["result"]["issues"] == ["Choose the required storage format."]
    assert "Choose the required storage format." not in str(snapshot["events"])
    command(new, "retry", task_id="store")
    while wave():
        pass
    assert state(new)["status"] == "completed"


def test_expiring_a_correction_lease_does_not_reset_automatic_retries(new):
    from app.factory.planning import PlanCorrection

    async def invalid(_):
        raise PlanCorrection("Correct the plan fields.", {"tokens": 2})

    assert wave(p=invalid)
    run_id, fence = engine._claim(SessionLocal, {"plan"}, 30)
    dispatch, = engine._prepare(SessionLocal, run_id, fence)
    assert dispatch.payload["feedback"] == "Correct the plan fields."
    with SessionLocal() as db:
        db.execute(update(FactoryRun).where(FactoryRun.id == new).values(lease_until=utc_now() - timedelta(seconds=1)))
        db.commit()
    assert wave(p=invalid) and state(new)["status"] == "failed"
    assert not wave(p=invalid)
