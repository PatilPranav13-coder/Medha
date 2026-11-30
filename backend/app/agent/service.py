"""Short transactions for owner controls and private, bounded durable records."""
from __future__ import annotations

import hashlib
import json
from decimal import Decimal

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.agent.models import AgentEvent, AgentRun, AgentStep
from app.agent.schemas import ApprovalRequest, RunCreate
from app.gateway.models import BudgetCounter, ModelProfile
from app.gateway.profiles import profiles_for
from app.gateway.security import redact_data
from app.models import Project, User, utc_now

TERMINAL = frozenset({"succeeded", "failed", "cancelled", "budget_exhausted"})
EVENT_KINDS = frozenset({"step_started", "step_finished", "text_delta", "tool_call",
                       "approval_required", "verification", "budget", "done", "error"})


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def content_hash(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def clean(db: Session, value):
    envs = tuple(db.scalars(select(ModelProfile.api_key_env)))
    return redact_data(value, envs)


def preview(value, maximum: int = 2000) -> str:
    text = canonical(value)
    return text if len(text) <= maximum else text[:maximum // 2] + "\n[truncated]\n" + text[-maximum // 2:]


def public_data(value):
    # Opaque continuation and fencing state never leave the worker boundary.
    if isinstance(value, dict):
        return {key: public_data(item) for key, item in value.items()
                if key not in {"provider_state", "lease_token", "encrypted_content"}}
    if isinstance(value, list):
        return [public_data(item) for item in value]
    return value


def emit(db: Session, run: AgentRun, kind: str, payload: dict) -> None:
    if kind not in EVENT_KINDS:
        raise ValueError("invalid_event")
    safe = public_data(clean(db, payload))
    if len(canonical(safe).encode()) > 96_000:
        safe = {"truncated": True, "content_hash": content_hash(safe)}
    db.add(AgentEvent(run_id=run.id, kind=kind, payload=safe))


def owned_run(db: Session, user_id: str, run_id: str) -> AgentRun:
    row = db.scalar(select(AgentRun).where(AgentRun.id == run_id, AgentRun.user_id == user_id))
    if row is None:
        raise ValueError("not_found")
    return row


def unverified_report(text: str, reason: str = "No verification records have passed.") -> dict:
    return {"text": text, "verification": {"status": "unverified", "checks": [], "limitations": [reason]}}


def stopped_report(db: Session, run: AgentRun, reason: str) -> dict:
    """Retain applicable partial check evidence without declaring completion."""
    from dataclasses import replace
    from app.agent.verify.engine import context_for
    from app.agent.verify.records import summary
    context = context_for(db, run)
    if context.candidate != run.partial_report:
        context = replace(context, candidate=run.partial_report, candidate_hash=content_hash(run.partial_report))
    verification = summary(db, run, context, run.checkpoint.get("repairs", 0))
    verification["status"] = "unverified"
    verification["limitations"].append(reason)
    return {"text": run.partial_report, "verification": verification}


def create_run(db: Session, user_id: str, payload: RunCreate, *, commit: bool = True) -> AgentRun:
    if payload.project_id and db.scalar(select(Project.id).where(
            Project.id == payload.project_id, Project.user_id == user_id)) is None:
        raise ValueError("not_found")
    if payload.profile_id and payload.profile_id not in {row.id for row in profiles_for(db, user_id)}:
        raise ValueError("profile_unavailable")
    data = payload.model_dump(mode="json")
    if clean(db, data) != data:
        raise ValueError("credential_content_rejected")
    # Serialize every creation path on the existing owner row before counting.
    # The lock survives commit=False until the caller publishes all source data
    # or rolls back. No existing run is locked while acquiring this owner lock.
    locked = db.execute(update(User).where(User.id == user_id).values(id=User.id),
                        execution_options={"synchronize_session": False})
    if locked.rowcount != 1:
        raise ValueError("not_found")
    # A bounded history quota complements request rate limiting; no implicit deletion.
    if db.scalar(select(func.count()).select_from(AgentRun).where(AgentRun.user_id == user_id)) >= 500:
        raise ValueError("run_quota_exhausted")
    run = AgentRun(user_id=user_id, project_id=payload.project_id, goal=payload.goal.strip(),
        acceptance_criteria=data["acceptance_criteria"], bounds=data["bounds"], profile_id=payload.profile_id,
        task_type=payload.task_type, flags={"tool_allowlist": payload.tool_allowlist,
        "preapproved_tools": payload.preapproved_tools, "tainted": False},
        checkpoint={"phase": "plan", "messages": [], "tool_counts": {}, "repairs": 0})
    if not run.goal:
        raise ValueError("invalid_goal")
    db.add(run)
    db.flush()
    emit(db, run, "budget", {"state": "queued", "bounds": run.bounds})
    if commit:
        db.commit()
        db.refresh(run)
    else:
        # Reproduction creation must publish the run, frozen sources and parent
        # record in one transaction. No worker may claim a partial setup.
        db.flush()
    return run


def _change(db: Session, run: AgentRun, values: dict) -> None:
    result = db.execute(update(AgentRun).where(AgentRun.id == run.id, AgentRun.user_id == run.user_id,
        AgentRun.version == run.version).values(**values, version=AgentRun.version + 1,
        updated_at=utc_now()), execution_options={"synchronize_session": False})
    if result.rowcount != 1:
        db.rollback()
        raise ValueError("state_conflict")


def control_run(db: Session, user_id: str, run_id: str, action: str) -> AgentRun:
    run = owned_run(db, user_id, run_id)
    if action == "cancel":
        if run.state in TERMINAL:
            return run
        values = {"state": "cancelled", "lease_token": None, "lease_expires_at": None,
                  "completed_at": utc_now(), "pending_approval": None,
                  "final_report": stopped_report(db, run, "Run cancelled before completion.")}
    elif action == "pause" and run.state in {"queued", "running", "waiting_approval"}:
        values = {"state": "paused", "lease_token": None, "lease_expires_at": None}
    elif action == "resume" and run.state == "paused":
        if run.error_code == "uncertain_tool_outcome":
            raise ValueError("reconciliation_required")
        values = {"state": "waiting_approval" if run.pending_approval else "queued"}
    else:
        raise ValueError("state_conflict")
    _change(db, run, values)
    emit(db, run, "done" if action == "cancel" else "budget", {"state": values["state"]})
    db.commit()
    db.refresh(run)
    return run


def approve_run(db: Session, user_id: str, run_id: str, payload: ApprovalRequest) -> AgentRun:
    run = owned_run(db, user_id, run_id)
    pending = run.pending_approval
    if run.state != "waiting_approval" or not pending or pending["approval_hash"] != payload.approval_hash:
        raise ValueError("approval_conflict")
    checkpoint = dict(run.checkpoint)
    values = {"state": "queued", "pending_approval": None}
    required = []
    if "reproduction" in run.flags:
        from app.reproduction.contracts import validate_contract
        required = validate_contract(run.flags["reproduction"])["required_criteria"]
    if pending["kind"] == "plan":
        criteria = ([criterion.model_dump(mode="json") for criterion in payload.acceptance_criteria]
                    if payload.acceptance_criteria is not None else pending["action"]["acceptance_criteria"])
        if not criteria or clean(db, criteria) != criteria:
            raise ValueError("invalid_criteria")
        if any(criterion not in criteria for criterion in required):
            raise ValueError("reproduction_criteria_required")
        values["acceptance_criteria"] = criteria
        checkpoint["phase"] = "act"
        checkpoint["criteria_hash"] = content_hash(criteria)
    elif pending["kind"] == "tool":
        if payload.acceptance_criteria is not None:
            raise ValueError("invalid_criteria")
        if any(criterion not in run.acceptance_criteria for criterion in required):
            raise ValueError("reproduction_criteria_required")
        checkpoint["approved_action_hash"] = payload.approval_hash
    else:
        raise ValueError("approval_conflict")
    values["checkpoint"] = checkpoint
    _change(db, run, values)
    emit(db, run, "budget", {"state": "queued", "approved_hash": payload.approval_hash})
    db.commit()
    db.refresh(run)
    return run


def run_view(db: Session, run: AgentRun, include_steps: bool = True) -> dict:
    counter = db.get(BudgetCounter, f"run:{run.user_id}:{run.id}")
    usage = {"tokens": 0, "cost_usd": "0", "reserved_tokens": 0, "reserved_cost_usd": "0"}
    if counter:
        usage = {"tokens": counter.used_tokens + counter.reserved_tokens,
                 "cost_usd": str(Decimal(counter.used_cost_usd) + Decimal(counter.reserved_cost_usd)),
                 "reserved_tokens": counter.reserved_tokens, "reserved_cost_usd": str(counter.reserved_cost_usd)}
    result = {name: getattr(run, name) for name in ("id", "project_id", "goal", "state",
              "acceptance_criteria", "bounds", "partial_report", "final_report", "pending_approval",
              "error_code", "created_at", "updated_at", "completed_at")}
    report = result["final_report"]
    if isinstance(report, dict) and report.get("verification", {}).get("status") == "verified":
        # A persisted display label is never a substitute for its passing records.
        from app.agent.verify.engine import context_for
        from app.agent.verify.records import summary
        verification = summary(db, run, context_for(db, run), run.checkpoint.get("repairs", 0))
        result["final_report"] = {**report, "verification": verification}
    result["usage"] = usage
    result["permissions"] = {"tool_allowlist": run.flags.get("tool_allowlist", []),
                             "preapproved_tools": run.flags.get("preapproved_tools", []),
                             "tainted": bool(run.flags.get("tainted"))}
    result["steps"] = []
    if include_steps:
        for step in db.scalars(select(AgentStep).where(AgentStep.run_id == run.id).order_by(AgentStep.sequence)):
            result["steps"].append({name: getattr(step, name) for name in ("id", "sequence", "type", "status",
                "input_preview", "output_preview", "input_hash", "output_hash", "created_at", "completed_at")})
    return public_data(result)
