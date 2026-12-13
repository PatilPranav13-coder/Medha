"""Project creation, audit views and fenced owner-initiated workflow transitions."""
from __future__ import annotations

from datetime import timezone

from sqlalchemy import select, update

from app.factory.graph import PLATFORMS
from app.factory.models import FactoryAttempt, FactoryEvent, FactoryRun, FactoryTask
from app.models import Project, utc_now
from app.sandbox.workspace import validate_files


def emit(db, run, kind, status, content, *, task=None, sender="main", recipient="main", artifacts=(), issues=()):
    db.add(FactoryEvent(run_id=run.id, task_key=task, sender=sender, recipient=recipient,
                        event_type=kind, status=status, content=content, artifacts=list(artifacts), issues=list(issues)))


def tasks_for(db, run) -> list[FactoryTask]:
    return list(db.scalars(select(FactoryTask).where(FactoryTask.run_id == run.id).order_by(FactoryTask.key)))


def create_run(db, project_id, user_id, description, platforms, max_parallel, token_budget, model=None, web_runtime="auto", *, commit: bool = True):
    if not db.scalar(select(Project.id).where(Project.id == project_id, Project.user_id == user_id)):
        raise ValueError("project_not_found")
    if not isinstance(description, str) or not 1 <= len(description.strip()) <= 24000:
        raise ValueError("invalid_description")
    if not isinstance(platforms, list) or not platforms or not set(platforms).issubset(PLATFORMS):
        raise ValueError("invalid_platforms")
    if type(max_parallel) is not int or not 1 <= max_parallel <= 16:
        raise ValueError("invalid_parallelism")
    if type(token_budget) is not int or not 1 <= token_budget <= 10_000_000:
        raise ValueError("invalid_budget")
    if model is not None and (not isinstance(model, str) or len(model) > 160):
        raise ValueError("invalid_model")
    if web_runtime not in {"auto", "typescript", "node_server"} or web_runtime != "auto" and "web" not in platforms:
        raise ValueError("invalid_web_runtime")
    run = FactoryRun(project_id=project_id, web_runtime=web_runtime, user_id=user_id, description=description.strip(),
                     platforms=list(dict.fromkeys(platforms)), max_parallel=max_parallel,
                     token_budget=token_budget, model=model)
    db.add(run)
    db.flush()
    emit(db, run, "task_assigned", "queued", "The owner submitted requirements for planning.",
         sender="owner", recipient="main")
    if commit:
        db.commit()
    return run


def timestamp(date):
    if date is None:
        return None
    if not date.tzinfo:
        date = date.replace(tzinfo=timezone.utc)
    return date.isoformat()


def event_view(event, project_id):
    return {"id": event.id, "message_id": event.message_id, "project_id": project_id,
            "task_id": event.task_key, "from_agent": event.sender, "to_agent": event.recipient,
            "event_type": event.event_type, "status": event.status, "content": event.content,
            "artifacts": event.artifacts, "issues": event.issues, "timestamp": timestamp(event.created_at)}


def view(db, run):
    tasks = tasks_for(db, run)
    attempts = list(db.scalars(select(FactoryAttempt).where(FactoryAttempt.run_id == run.id)
                               .order_by(FactoryAttempt.started_at, FactoryAttempt.id)))
    by_id = {row.id: row for row in attempts}
    reports = []
    for t in tasks:
        last = by_id.get(t.agent_id)
        reports.append({**t.spec, "id": t.key, "agent_id": t.agent_id, "status": t.status,
                        "attempts": t.attempts, "retry_count": t.retries, "error": t.error,
                        "started_at": timestamp(t.started_at), "completed_at": timestamp(t.completed_at),
                        "workspace_id": t.agent_id, "workspace_hash": last.digest if last else None,
                        "tokens": last.tokens if last else 0, "summary": t.result.get("summary", ""),
                        "result": t.result})
    events = db.scalars(select(FactoryEvent).where(FactoryEvent.run_id == run.id).order_by(FactoryEvent.id))
    return {"id": run.id, "project_id": run.project_id, "description": run.description, "platforms": run.platforms,
            "max_parallel": run.max_parallel, "token_budget": run.token_budget, "model": run.model, "web_runtime": run.web_runtime,
            "tokens_used": run.tokens_used, "tokens_reserved": run.reserved_tokens,
            "unconfirmed_tokens": run.unconfirmed_tokens, "revision": run.revision, "plan": run.plan,
            "status": run.status, "error": run.error, "files": run.files, "tasks": reports,
            "build_history": [{"attempt_id": a.id, "revision": a.revision, "status": a.status,
                               "source_sha256": a.result["receipt"].get("source_sha256"),
                               "checks": a.result["receipt"]["checks"],
                               "downloadable": any(b.get("platform") == "web" and b.get("status") == "passed"
                                                   for b in a.result["receipt"]["builds"])}
                              for a in attempts if a.task_key == "__verify" and a.result.get("receipt")],
            "verification": run.verification, "created_at": timestamp(run.created_at), "updated_at": timestamp(run.updated_at),
            "events": [event_view(e, run.project_id) for e in events],
            "agents": [{"id": a.id, "role": a.role, "task_id": a.task_key, "model": a.model,
                        "status": a.status, "revision": a.revision, "tokens": a.tokens,
                        "started_at": timestamp(a.started_at), "completed_at": timestamp(a.completed_at),
                        "workspace_hash": a.digest, "paths": list(a.result.get("files", {}))} for a in attempts]}


def settle(run, attempt, usage=None):
    """An interrupted provider call may already have consumed its reservation."""
    if not isinstance(usage, dict) or type(usage.get("tokens")) is not int or usage["tokens"] < 0:
        run.unconfirmed_tokens += attempt.reserved
    else:
        attempt.tokens = usage["tokens"]
        run.tokens_used += attempt.tokens
    run.reserved_tokens -= attempt.reserved
    attempt.reserved = 0
    attempt.completed_at = utc_now()


def abandon(db, run, reason):
    for attempt in db.scalars(select(FactoryAttempt).where(FactoryAttempt.run_id == run.id,
                                                            FactoryAttempt.status == "running")):
        settle(run, attempt)
        attempt.status = "cancelled"
        emit(db, run, "task_failed", "cancelled", reason, task=attempt.task_key, recipient=attempt.id)
    run.lease_token = run.lease_until = None


def control(db, run, action, task_id=None, instruction=None, platforms=None):
    # Taking a writer lock before loading the row also serializes mutations on SQLite.
    db.execute(update(FactoryRun).where(FactoryRun.id == run.id).values(updated_at=utc_now()))
    db.refresh(run)
    tasks = {t.key: t for t in tasks_for(db, run)}
    try:
        if action == "approve" and run.status == "awaiting_approval":
            run.status = "running"
            emit(db, run, "integration_requested", "approved", "Owner approved the plan and its file boundaries.",
                 sender="owner")
        elif action == "pause" and run.status in {"planning", "queued", "running", "verifying"}:
            # Fencing first prevents a late worker from publishing after a pause.
            abandon(db, run, "Paused by owner. In-flight work will be rescheduled.")
            for task in tasks.values():
                if task.status == "running":
                    task.status = "pending"
            run.resume_status = "queued" if run.status == "planning" else run.status
            run.status = "paused"
            emit(db, run, "task_progress", "paused", "Owner paused execution.", sender="owner")
        elif action == "resume" and run.status == "paused" and run.resume_status in {"queued", "running", "verifying"}:
            run.status, run.resume_status = run.resume_status, None
            emit(db, run, "task_progress", run.status, "Owner resumed execution.", sender="owner")
        elif action == "cancel" and run.status not in {"completed", "cancelled"}:
            abandon(db, run, "Run cancelled.")
            for t in tasks.values():
                if t.status != "completed":
                    t.status, t.completed_at = "cancelled", utc_now()
            run.status = "cancelled"
            emit(db, run, "task_failed", "cancelled", "Owner cancelled the run.", sender="owner")
        elif action == "stop_task" and task_id in tasks and run.status == "running":
            t = tasks[task_id]
            if t.status not in {"running", "pending", "blocked"}:
                raise ValueError("task_not_active")
            if t.status == "running":
                a = db.get(FactoryAttempt, t.agent_id)
                if a and a.status == "running":
                    settle(run, a)
                    a.status = "cancelled"
            t.status, t.completed_at = "cancelled", utc_now()
            emit(db, run, "task_blocked", "cancelled", "Owner stopped this assignment.", task=t.key, sender="owner")
        elif action == "retry" and run.status in {"running", "failed", "blocked"}:
            if task_id:
                if run.status == "failed" and run.error.startswith("plan_"):
                    raise ValueError("retry_plan_first")
                t = tasks.get(task_id)
                if not t or t.status not in {"failed", "cancelled", "blocked"}:
                    raise ValueError("task_not_retryable")
                t.status, t.retries, t.error = "pending", 0, ""
                run.status = "running"
            elif run.status in {"blocked", "failed"}:
                if run.error.startswith("plan_") or not run.plan:
                    run.status = "queued"
                elif all(t.status == "completed" for t in tasks.values()):
                    run.status = "running"
                else:
                    for t in tasks.values():
                        if t.status in {"failed", "blocked", "cancelled"}:
                            t.status, t.retries, t.error = "pending", 0, ""
                    run.status = "running"
            else:
                raise ValueError("choose_failed_task")
            if run.files:
                run.base_files, run.files = run.files, {}
            run.prior_verification, run.verification = run.verification or run.prior_verification, {}
            run.error = ""
            emit(db, run, "task_reassigned", run.status, "Owner requested another attempt.", task=task_id, sender="owner")
        elif action == "revise" and run.status != "cancelled":
            if run.revision >= 32:
                raise ValueError("revision_limit")
            if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 4000:
                raise ValueError("invalid_instruction")
            description = run.description + "\n\nOwner revision:\n" + instruction.strip()
            if len(description) > 24000:
                raise ValueError("description_limit")
            if platforms is not None:
                if (not isinstance(platforms, list) or not platforms or not set(platforms).issubset(PLATFORMS)
                        or run.web_runtime != "auto" and "web" not in platforms):
                    raise ValueError("invalid_platforms")
                run.platforms = list(dict.fromkeys(platforms))
            abandon(db, run, "Owner requested replanning.")
            for t in tasks.values():
                if t.status == "running":
                    t.status = "pending"
            run.description, run.status, run.error = description, "queued", ""
            run.revision += 1
            baseline = dict(run.base_files)
            baseline.update(run.files)
            for t in tasks.values():
                if t.status == "completed":
                    baseline.update(t.result.get("files", {}))
            run.base_files, run.files = validate_files(baseline), {}
            run.prior_verification, run.verification = run.verification or run.prior_verification, {}
            # Only an explicit owner revision may replace the acceptance suite.
            run.prior_verification = {k: v for k, v in run.prior_verification.items() if k != "repair_guard"}
            emit(db, run, "task_assigned", "queued", "Owner revised the requirements.", sender="owner")
        else:
            raise ValueError("invalid_transition")
        db.commit()
        return run
    except Exception:
        db.rollback()
        raise
