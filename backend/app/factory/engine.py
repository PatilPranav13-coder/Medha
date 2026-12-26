"""Lease one project wave, dispatch independent specialists, then fence every result."""
from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import timedelta

from sqlalchemy import func, or_, select, update

from app.core.config import settings
from app.factory import repair
from app.factory.builds import distribution, source_digest, source_zip
from app.factory.profiles import registry
from app.factory import node_contract
from app.factory.graph import digest, integrate, validate_plan, validated_patch, verification_passed
from app.factory.model_io import planning_limit
from app.factory.models import FactoryAttempt, FactoryRun, FactoryTask
from app.factory.planning import PlanCorrection
from app.factory.specialists import SpecialistBlocked
from app.factory.state import abandon, control, create_run, emit, settle, tasks_for, view
from app.models import new_id, utc_now

__all__ = ["control", "create_run", "view", "run_once"]
Callback = Callable[[dict], Awaitable[dict]]
STATES = {"plan": {"queued", "planning"}, "task": {"running"}, "verify": {"verifying"}}
MAX_RETRIES = 2
MAX_ATTEMPTS = 384
ARCHIVE_LIMIT = 16 * 1024 * 1024


@dataclass(frozen=True)
class Dispatch:
    run_id: str
    fence: str
    attempt: str
    phase: str
    task_key: str
    payload: dict


def _active(db, run_id, token):
    # Update first to acquire a writer fence on SQLite as well as PostgreSQL.
    now = utc_now()
    written = db.execute(update(FactoryRun).where(FactoryRun.id == run_id, FactoryRun.lease_token == token,
                         FactoryRun.lease_until > now).values(updated_at=now))
    if written.rowcount != 1:
        return None
    return db.get(FactoryRun, run_id, populate_existing=True)


def _claim(factory, phases, lease):
    states = set().union(*(STATES[p] for p in phases))
    now = utc_now()
    eligible = (FactoryRun.status.in_(states), or_(FactoryRun.lease_token.is_(None), FactoryRun.lease_until <= now))
    with factory() as db:
        stmt = select(FactoryRun.id).where(*eligible).order_by(FactoryRun.updated_at, FactoryRun.id).limit(1)
        if db.get_bind().dialect.name == "postgresql":
            stmt = stmt.with_for_update(skip_locked=True)
        run_id = db.scalar(stmt)
        if not run_id:
            return None
        token = new_id()
        claimed = db.execute(update(FactoryRun).where(FactoryRun.id == run_id, *eligible)
                             .values(lease_token=token, lease_until=now + timedelta(seconds=lease), updated_at=now))
        if claimed.rowcount != 1:
            return None
        run = db.get(FactoryRun, run_id)
        # After a crash, the provider may already have consumed its reserved tokens.
        abandoned_attempts = list(db.scalars(select(FactoryAttempt).where(
            FactoryAttempt.run_id == run_id, FactoryAttempt.status == "running")))
        for attempt in abandoned_attempts:
            settle(run, attempt)
            attempt.status = "expired"
            emit(db, run, "task_failed", "expired", "Worker lease expired.", task=attempt.task_key)
        for task in tasks_for(db, run):
            if task.status == "running":
                task.retries += 1
                task.status = "failed" if task.retries > MAX_RETRIES else "pending"
                task.error = "worker_lease_expired"
                emit(db, run, "task_reassigned", task.status, "Recovered an interrupted assignment.", task=task.key)
        db.commit()
        return run_id, token


def _remaining(run) -> int:
    return max(0, run.token_budget - run.reserved_tokens - run.unconfirmed_tokens - run.tokens_used)


def _application(run):
    return {"user_id": run.user_id, "project_id": run.project_id, "run_id": run.id, "revision": run.revision,
            "description": run.description, "platforms": run.platforms, "web_runtime": run.web_runtime, "model": run.model,
            "token_budget": run.token_budget, "max_parallel": run.max_parallel}


def _dispatch(db, run, phase, key, role, amount, payload):
    attempt = FactoryAttempt(run_id=run.id, task_key=key, role=role, revision=run.revision,
                             status="running", reserved=amount, model=run.model,
                             base_hash=payload.get("base_hash", ""))
    db.add(attempt)
    db.flush()
    run.reserved_tokens += amount
    payload = {**_application(run), **payload, "agent_id": attempt.id, "workspace_id": attempt.id,
               "remaining_tokens": amount, "max_call_tokens": amount}
    emit(db, run, "task_assigned", "assigned", "Main agent assigned the work.", task=key, recipient=attempt.id)
    emit(db, run, "task_started", "running", "Assignment started.", task=key, sender=attempt.id)
    return Dispatch(run.id, run.lease_token, attempt.id, phase, key, copy.deepcopy(payload))


def _prepare(factory, run_id, fence):
    with factory() as db:
        run = _active(db, run_id, fence)
        if not run:
            return []
        dispatches = []
        tasks = tasks_for(db, run)
        count = db.scalar(select(func.count()).select_from(FactoryAttempt).where(FactoryAttempt.run_id == run_id))
        if count >= MAX_ATTEMPTS:
            run.status, run.error = "blocked", "assignment_limit"
            emit(db, run, "task_blocked", run.status, "The run reached its assignment limit.")
        elif run.status in {"queued", "planning"}:
            if not _remaining(run):
                run.status, run.error = "failed", "plan_budget_exhausted"
            else:
                run.status = "planning"
                amount = min(_remaining(run), planning_limit(run.token_budget))
                feedback_field = FactoryAttempt.result["plan_feedback"].as_string()
                feedback = db.scalar(select(feedback_field).where(
                    FactoryAttempt.run_id == run.id, FactoryAttempt.task_key == "__plan",
                    FactoryAttempt.revision == run.revision, feedback_field.is_not(None))
                    .order_by(FactoryAttempt.started_at.desc(), FactoryAttempt.id.desc()).limit(1))
                from app.intelligence.factory_context import attach
                dispatch = _dispatch(db, run, "plan", "__plan", "main", amount, {
                    "feedback": feedback,
                    "previous_plan": run.plan, "previous_verification": run.prior_verification or run.verification,
                    "previous_tasks": [{"id": t.key, "status": t.status, "summary": t.result.get("summary", "")}
                                       for t in tasks]})
                attach(db, run, dispatch.payload)
                dispatches.append(dispatch)
        elif run.status == "verifying":
            dispatches.append(_dispatch(db, run, "verify", "__verify", "verification", 0, {
                "files": run.files, "plan": run.plan, "source_hash": digest(run.files),
                "repair_guard": run.prior_verification.get("repair_guard"),
                "tasks": [{**t.spec, "summary": t.result.get("summary", "")} for t in tasks]}))
        else:
            dispatches = _schedule_tasks(db, run, tasks, MAX_ATTEMPTS - count)
        if not dispatches:
            run.lease_token = run.lease_until = None
        db.commit()
        return dispatches


def _schedule_tasks(db, run, tasks, available_slots):
    by_key = {t.key: t for t in tasks}
    ready = []
    for spec in run.plan["tasks"]:  # Saved in topological order.
        t = by_key[spec["id"]]
        if t.status not in {"pending", "blocked"}:
            continue
        parents = [by_key[key] for key in spec["dependencies"]]
        if any(p.status in {"failed", "cancelled", "blocked"} for p in parents):
            if t.status != "blocked":
                emit(db, run, "task_blocked", "blocked", "A prerequisite has not succeeded.", task=t.key)
            t.status = "blocked"
        else:
            t.status = "pending"
            if all(p.status == "completed" for p in parents):
                ready.append(t)
    if all(t.status == "completed" for t in tasks):
        try:
            files = integrate(tasks)
            run.files = registry.prepare(files, run.web_runtime) if "web" in run.platforms else files
            run.status, run.error = "verifying", ""
            emit(db, run, "integration_requested", "verifying", "Integrated all owned patches for verification.",
                 artifacts=sorted(run.files))
        except ValueError as exc:
            run.status, run.error = "blocked", _code(exc)
            emit(db, run, "task_blocked", run.status, "Integration failed.", issues=[run.error])
        return []
    if not ready or not _remaining(run):
        run.status, run.error = "blocked", "blocked_dependencies" if not ready else "token_budget_exhausted"
        emit(db, run, "task_blocked", run.status, "Execution is blocked.", issues=[run.error])
        return []
    ready.sort(key=lambda t: (-t.spec["priority"], t.key))
    unfinished = sum(t.status in {"pending", "blocked"} for t in tasks)
    amount = max(1, _remaining(run) // unfinished)
    dispatches = []
    for t in ready[:min(run.max_parallel, available_slots)]:
        reservation = min(amount, _remaining(run))
        if not reservation:
            break
        workspace = {path: run.base_files[path] for path in t.spec["paths"] if path in run.base_files}
        payload = {"task": t.spec, "plan": run.plan, "workspace": workspace, "base_hash": digest(workspace),
                   "dependencies": {p: by_key[p].result for p in t.spec["dependencies"]},
                   "previous_error": t.error, "previous_result": t.result,
                   "feedback": [c.get("error") for c in run.prior_verification.get("checks", [])
                                if c.get("error") and c.get("status") == "failed"][:8]}
        work = _dispatch(db, run, "task", t.key, t.spec["role"], reservation, payload)
        t.agent_id, t.status, t.started_at, t.completed_at = work.attempt, "running", utc_now(), None
        t.attempts += 1
        dispatches.append(work)
    return dispatches


def _apply_plan(db, run, plan, order):
    repair.validate_replan(plan, run.prior_verification.get("repair_guard", {}))
    indexed = {spec["id"]: spec for spec in plan["tasks"]}
    old = {t.key: t for t in tasks_for(db, run)}
    retained = set()
    invalidate = plan.get("repair_tasks", [])
    if not isinstance(invalidate, list) or any(not isinstance(k, str) or k not in indexed for k in invalidate):
        raise ValueError("invalid_repair_tasks")
    # Specialists receive the whole plan. A change to shared requirements can
    # make a completed artifact stale even when the task description is equal.
    shared_changed = any(run.plan.get(key) != plan.get(key)
                         for key in ("prd", "features", "architecture", "stack", "specialists"))
    for key in order:
        spec = indexed[key]
        task = old.pop(key, None)
        if task is None:
            db.add(FactoryTask(run_id=run.id, key=key, spec=spec))
        elif (not shared_changed and key not in invalidate and task.status == "completed" and spec == task.spec
              and set(spec["dependencies"]) <= retained):
            retained.add(key)
        else:
            task.spec, task.result, task.status, task.retries = spec, {}, "pending", 0
            task.agent_id, task.started_at, task.completed_at, task.error = None, None, None, ""
    for removed in old.values():
        db.delete(removed)
    run.plan, run.status, run.error = plan, "awaiting_approval", ""
    run.verification = {}
    emit(db, run, "approval_required", "awaiting_approval", "The plan and task dependencies are ready for review.",
         recipient="owner")


def _code(exc):
    # Stable operation codes only; provider exceptions may contain URLs, credentials or prompts.
    safe = {"invalid_task_count", "invalid_task_id", "invalid_role", "missing_task_specification",
            "invalid_task_inputs", "duplicate_dependency", "invalid_priority", "overlapping_file_ownership",
            "unknown_dependency", "cyclic_dependencies", "invalid_plan", "invalid_task", "conflicting_file_tree",
            "invalid_requirements", "invalid_architecture", "invalid_task_result", "file_ownership_or_deliverable_mismatch",
            "invalid_task_summary", "invalid_task_issues", "conflicting_artifact", "no_source_files", "workspace_unsafe",
            "workspace_quota", "invalid_files", "reserved_file_path", "invalid_usage", "task_timeout",
            "source_snapshot_changed", "invalid_verification_result", "token_budget_exceeded", "invalid_repair_tasks"}
    safe.update({"factory_model_disabled", "factory_model_profile_unavailable", "factory_model_budget",
                 "factory_model_provider_unavailable", "factory_model_invalid_output", "factory_model_task_blocked",
                 "factory_model_tool_error"})
    value = getattr(exc, "code", None) or str(exc)
    return value if value in safe else "worker_failed"


def _archive_web(run: FactoryRun, attempt: FactoryAttempt, result: dict) -> None:
    """Keep source and compiled output private, with a separate bounded receipt per attempt."""
    if result.get("source_sha256") != source_digest(source_zip(run.files)):
        raise ValueError("source_snapshot_changed")
    web = next((b for b in result["builds"] if b.get("platform") == "web"), None)
    if not web:
        raise ValueError("invalid_verification_result")
    if web.get("status") == "passed" and getattr(run, "web_runtime", "auto") == "node_server":
        node_contract.verify_receipt(run.files, result, web, run.revision, run.prior_verification.get("repair_guard", {}))
        web["attempt_id"] = attempt.id
    elif web.get("status") == "passed":
        baseline = run.prior_verification.get("repair_guard", {})
        if repair.violation(baseline, run.files, result["source_sha256"]):
            raise ValueError("invalid_verification_result")
        resolved = registry.validate(run.files)
        profiles = (registry.NODE, registry.PDF if resolved.pdf else registry.PYTHON)
        required = {stage.name for profile in profiles for stage in profile.stages}
        required.update({"Source package", "Dependency policy", "Security scan", "Static analysis"})
        passed = {c["name"]: c for c in result["checks"] if c["status"] == "passed"}
        if baseline and passed.get("Regression protection", {}).get("tests_sha256") != baseline["tests_sha256"]:
            raise ValueError("invalid_verification_result")
        if (web.get("provider") != "profiles" or web.get("source_sha256") != result["source_sha256"]
                or web.get("revision") != run.revision or not required <= passed.keys()
                or passed["HTTP startup"].get("asset_sha256") != web.get("asset_sha256")
                or passed["TypeScript compilation"].get("output_sha256") != web.get("asset_sha256")):
            raise ValueError("invalid_verification_result")
        if (passed["Dependency policy"].get("dependencies") != resolved.provenance()
                or web.get("images") != {p.selector: p.image_id() for p in profiles}):
            raise ValueError("invalid_verification_result")
        for profile in profiles:
            if any(passed[stage.name].get("profile") != profile.selector
                   or passed[stage.name].get("resources", {}).get("image_id") != profile.image_id()
                   or passed[stage.name].get("exit_code") != 0 for stage in profile.stages):
                raise ValueError("invalid_verification_result")
        distribution(web, run.files)
        web["attempt_id"] = attempt.id
    archived = {"snapshot": run.files, "receipt": copy.deepcopy(result)}
    # Never send compiled assets to a planner as repair context or in event logs.
    web.pop("outputs", None)
    size = len(json.dumps(archived, ensure_ascii=False, separators=(",", ":")).encode())
    if run.archive_bytes + size > ARCHIVE_LIMIT:
        raise ValueError("workspace_quota")
    run.archive_bytes += size
    attempt.result = archived


def _finish(factory, dispatch, result, error, usage):
    with factory() as db:
        run = _active(db, dispatch.run_id, dispatch.fence)
        if not run:
            return
        attempt = db.get(FactoryAttempt, dispatch.attempt)
        if attempt.status != "running":
            return
        t = db.scalar(select(FactoryTask).where(FactoryTask.run_id == run.id,
                                                FactoryTask.key == dispatch.task_key)) if dispatch.phase == "task" else None
        reserved = attempt.reserved
        settle(run, attempt, usage)
        try:
            emit(db, run, "task_progress", "validating", "The worker returned; checking its result.",
                 task=dispatch.task_key, sender=attempt.id)
            if isinstance(error, (PlanCorrection, SpecialistBlocked)):
                raise error
            if error:
                raise ValueError(error)
            if not isinstance(result, dict):
                raise ValueError("invalid_task_result")
            if dispatch.phase != "verify":
                if not isinstance(usage, dict) or type(usage.get("tokens")) is not int or usage["tokens"] < 0:
                    raise ValueError("invalid_usage")
                if usage["tokens"] > reserved:
                    raise ValueError("token_budget_exceeded")
            if dispatch.phase == "plan":
                plan, order = validate_plan(result)
                _apply_plan(db, run, plan, order)
            elif dispatch.phase == "task":
                baseline = {p: run.base_files[p] for p in t.spec["paths"] if p in run.base_files}
                if attempt.base_hash != digest(baseline):
                    raise ValueError("source_snapshot_changed")
                patch = validated_patch(t.spec, result)
                size = len(json.dumps(patch, ensure_ascii=False, separators=(",", ":")).encode())
                if run.archive_bytes + size > ARCHIVE_LIMIT:
                    raise ValueError("workspace_quota")
                run.archive_bytes += size
                t.result, t.status, t.completed_at, t.error = patch, "completed", utc_now(), ""
                attempt.result, attempt.digest = patch, digest(patch["files"])
                if patch["files"]:
                    emit(db, run, "artifact_created", t.status, "Specialist submitted its workspace snapshot.",
                         task=t.key, sender=attempt.id, artifacts=sorted(patch["files"]))
                emit(db, run, "dependency_completed", t.status, "Dependants may use the completed result.",
                     task=t.key, sender=attempt.id)
            else:
                if len(json.dumps(result, allow_nan=False).encode()) > 16_000_000:
                    raise ValueError("invalid_verification_result")
                if digest(run.files) != dispatch.payload["source_hash"]:
                    raise ValueError("source_snapshot_changed")
                if "web" in run.platforms and registry.uses_client(run.files):
                    repair.diagnose(result, run.plan)
                    _archive_web(run, attempt, result)
                baseline = run.prior_verification.get("repair_guard")
                if baseline and not result.get("passed"):
                    result["repair_guard"] = baseline
                run.verification = result
                if verification_passed(result, run.platforms):
                    run.status, run.error = "completed", ""
                elif (not result.get("passed") and isinstance(result.get("checks"), list)
                      and any(isinstance(c, dict) and c.get("status") == "failed" for c in result["checks"])
                      and not any(isinstance(c, dict) and c.get("status") == "unavailable" for c in result["checks"])
                      and run.repair_rounds < min(2, max(0, settings.factory_repair_limit)) and run.revision < 32 and _remaining(run) > 0):
                    if registry.uses_client(run.files) and "web" in run.platforms:
                        result["repair_guard"] = repair.guard(run.files, run.plan, run.prior_verification,
                                                              result["source_sha256"])
                    run.repair_rounds += 1
                    run.revision += 1
                    run.base_files, run.files = dict(run.files), {}
                    run.prior_verification, run.verification = result, {}
                    run.status, run.error = "queued", "verification_replan"
                    emit(db, run, "task_reassigned", "queued", "The main agent will replan using failed verification evidence.")
                else:
                    run.status, run.error = "blocked", "verification_not_passed"
                    emit(db, run, "task_blocked", run.status, "Verification or a required platform build did not pass.",
                         issues=[run.error])
                attempt.digest = dispatch.payload["source_hash"]
            attempt.status = "blocked" if dispatch.phase == "verify" and run.status != "completed" else "completed"
            emit(db, run, "task_completed" if attempt.status == "completed" else "task_blocked", attempt.status,
                 "Assignment finished.", task=dispatch.task_key, sender=attempt.id)
        except (ValueError, TypeError, KeyError) as exc:
            code = _code(exc)
            plan_feedback = str(exc)[:600] if dispatch.phase == "plan" and isinstance(exc, PlanCorrection) else None
            attempt.status = "failed"
            emit(db, run, "task_failed", "failed", plan_feedback or "Assignment did not pass its checks.",
                 task=dispatch.task_key, sender=attempt.id, issues=[code])
            if code == "factory_model_task_blocked":
                emit(db, run, "agent_question", "blocked", "The specialist requires updated instructions.",
                     task=dispatch.task_key, sender=attempt.id, recipient="owner", issues=[code])
            if t:
                if isinstance(exc, SpecialistBlocked):
                    t.result = {"issues": exc.issues}
                t.retries += 1
                stop = t.retries > MAX_RETRIES or code == "factory_model_task_blocked"
                t.status, t.error, t.completed_at = "failed" if stop else "pending", code, utc_now()
                if t.status == "pending":
                    emit(db, run, "task_reassigned", t.status, "A new specialist attempt will be dispatched.", task=t.key)
            else:
                run.status, run.error = "failed", dispatch.phase + "_" + code
                if dispatch.phase == "plan" and plan_feedback:
                    attempt.result = {"plan_feedback": plan_feedback}
                    if not dispatch.payload.get("feedback") and _remaining(run) > 0:
                        run.status, run.error = "queued", ""
                        emit(db, run, "task_reassigned", "queued", "The planner will correct the invalid plan once.")
        db.commit()


async def run_once(session_factory, planner: Callback, specialist: Callback, verifier: Callback, *,
                   phases: set[str] | None = None, lease_seconds: float = 30, timeout_seconds: float = 180) -> bool:
    phases = set(STATES) if phases is None else phases
    if not phases <= STATES.keys() or not 1 <= lease_seconds <= 300 or not 0 < timeout_seconds <= 3600:
        raise ValueError("invalid_worker_configuration")
    if not phases:
        return False
    claim = _claim(session_factory, phases, lease_seconds)
    if claim is None:
        return False
    run_id, fence = claim
    dispatches = _prepare(session_factory, run_id, fence)
    callbacks = {"plan": planner, "task": specialist, "verify": verifier}

    async def perform(d):
        result = error = usage = None
        try:
            def progress(stage: str) -> None:
                with session_factory() as db:
                    run = _active(db, d.run_id, d.fence)
                    if not run or run.status != "verifying":
                        raise asyncio.CancelledError
                    emit(db, run, "build_stage", "running", stage, task=d.task_key, sender=d.attempt)
                    db.commit()

            inputs = {**d.payload, "progress": progress} if d.phase == "verify" else d.payload
            result = await asyncio.wait_for(callbacks[d.phase](inputs), timeout_seconds)
            if isinstance(result, dict):
                usage = result.get("usage", {"tokens": 0} if d.phase == "verify" else None)
        except TimeoutError:
            error = "task_timeout"
        except Exception as exc:
            usage = getattr(exc, "usage", None)
            error = exc if isinstance(exc, (PlanCorrection, SpecialistBlocked)) else _code(exc)
        _finish(session_factory, d, result, error, usage)

    work = {asyncio.create_task(perform(d)): d for d in dispatches}
    try:
        pending = set(work)
        while pending:
            done, pending = await asyncio.wait(pending, timeout=min(lease_seconds / 3, 1),
                                               return_when=asyncio.FIRST_COMPLETED)
            for finished in done:
                if not finished.cancelled():
                    finished.result()
            if not pending:
                break
            with session_factory() as db:
                run = _active(db, run_id, fence)
                if not run:
                    break
                run.lease_until = utc_now() + timedelta(seconds=lease_seconds)
                for future in pending:
                    attempt = db.get(FactoryAttempt, work[future].attempt)
                    if attempt is None or attempt.status != "running":
                        future.cancel()
                db.commit()
    finally:
        for job in work:
            if not job.done():
                job.cancel()
        await asyncio.gather(*work, return_exceptions=True)
        with session_factory() as db:
            run = _active(db, run_id, fence)
            if run:
                # Do not release a lease with an uncharged interrupted invocation.
                abandon(db, run, "Worker stopped before the callback completed.")
                db.commit()
    return True
