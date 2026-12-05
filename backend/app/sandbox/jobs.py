"""Owner/claim scoped sandbox queue; only a separately launched worker drains it."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import re

from sqlalchemy import and_, or_, select, update

from app.agent.models import AgentRun
from app.agent.queue import Claim, fenced_run
from app.agent.service import canonical, clean, content_hash
from app.core.config import settings
from app.models import new_id, utc_now
from app.sandbox.models import SandboxJob

TERMINAL = frozenset({"succeeded", "failed", "cancelled"})
OPERATIONS = frozenset({"execute", "workspace_read", "workspace_write", "workspace_list"})


def validate_specification(operation: str, spec: dict) -> None:
    # The runner applies language/path/resource validation again before execution.
    if operation not in OPERATIONS or not isinstance(spec, dict):
        raise ValueError("invalid_sandbox_specification")
    allowed = {"execute": {"language", "files", "command", "limits", "check_mode"},
               "workspace_read": {"path", "offset", "length"}, "workspace_write": {"path", "content"}, "workspace_list": set()}
    if set(spec) - allowed[operation] or len(canonical(spec).encode()) > 1_500_000:
        raise ValueError("invalid_sandbox_specification")
    if operation == "execute":
        if (spec.get("language") not in {"python", "node"} or not isinstance(spec.get("files", {}), dict)
                or not isinstance(spec.get("command"), list) or not 1 <= len(spec["command"]) <= 32
                or any(not isinstance(arg, str) or len(arg) > 1000 for arg in spec["command"])
                or not isinstance(spec.get("limits", {}), dict)):
            raise ValueError("invalid_sandbox_specification")
        from app.sandbox.runner import SandboxLimits, validate_check_mode, validate_command
        from app.sandbox.workspace import validate_files
        limits = SandboxLimits(**spec.get("limits", {}))
        if (limits.workspace_bytes > 8 * 1024 * 1024 or limits.max_files > 128
                or limits.max_file_bytes > 1024 * 1024 or limits.max_output_bytes > 65_536):
            raise ValueError("sandbox_limits_exceeded")
        validate_command(spec["language"], spec["command"])
        if "check_mode" in spec and spec["check_mode"] is None:
            raise ValueError("invalid_check_mode")
        validate_check_mode(spec["language"], spec["command"], spec.get("check_mode"))
        validate_files(spec.get("files", {}), max_bytes=limits.workspace_bytes,
                       max_files=limits.max_files, max_file_bytes=limits.max_file_bytes)
    elif operation in {"workspace_read", "workspace_write"}:
        if not isinstance(spec.get("path"), str) or len(spec["path"]) > 240:
            raise ValueError("invalid_sandbox_specification")
        from app.sandbox.workspace import safe_relative_path
        safe_relative_path(spec["path"])
        if operation == "workspace_read" and (type(spec.get("offset", 0)) is not int
                or not 0 <= spec.get("offset", 0) <= 1_000_000 or type(spec.get("length", 16_384)) is not int
                or not 1 <= spec.get("length", 16_384) <= 16_384):
            raise ValueError("invalid_sandbox_specification")
        if operation == "workspace_write" and (not isinstance(spec.get("content"), str)
                                               or len(spec["content"].encode()) > 128_000):
            raise ValueError("invalid_sandbox_specification")


def enqueue(db, user_id: str, run_id: str, agent_claim_token: str,
            action_id: str, operation: str, specification: dict) -> SandboxJob:
    if not settings.agent_enabled or not settings.sandbox_enabled:
        raise ValueError("sandbox_disabled")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", action_id):
        raise ValueError("invalid_action_id")
    # Owner lookup precedes fencing, so even a guessed worker token is insufficient.
    owner = db.scalar(select(AgentRun.user_id).where(AgentRun.id == run_id))
    if owner != user_id:
        raise ValueError("not_found")
    run = fenced_run(db, Claim(run_id, agent_claim_token))
    validate_specification(operation, specification)
    if clean(db, specification) != specification:
        raise ValueError("credential_content_rejected")
    digest = content_hash({"operation": operation, "specification": specification})
    existing = db.scalar(select(SandboxJob).where(SandboxJob.run_id == run_id, SandboxJob.action_id == action_id))
    if existing:
        if existing.user_id != user_id or existing.specification_hash != digest:
            raise ValueError("action_conflict")
        if existing.agent_claim_token != agent_claim_token and existing.state not in TERMINAL:
            # A recovered agent observes the cancelled old attempt; it never silently
            # hands an in-flight operation to a different authority/claim.
            existing.cancel_requested = True
        db.commit()
        return existing
    row = SandboxJob(user_id=user_id, run_id=run.id, agent_claim_token=agent_claim_token,
        action_id=action_id, operation=operation, specification=specification, specification_hash=digest)
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def cancel_job(db, user_id: str, job_id: str, agent_claim_token: str) -> bool:
    result = db.execute(update(SandboxJob).where(SandboxJob.id == job_id, SandboxJob.user_id == user_id,
        SandboxJob.agent_claim_token == agent_claim_token, SandboxJob.state.not_in(TERMINAL))
        .values(cancel_requested=True, updated_at=utc_now()), execution_options={"synchronize_session": False})
    db.commit()
    return result.rowcount == 1


@dataclass(frozen=True)
class JobClaim:
    job_id: str
    token: str
    previous_token: str | None = None


def claim_job(session_factory, lease_seconds: float = 30) -> JobClaim | None:
    if not 1 <= lease_seconds <= 300:
        raise ValueError("invalid_lease")
    now = utc_now()
    eligible = or_(SandboxJob.state == "queued", and_(SandboxJob.state == "running", SandboxJob.lease_expires_at < now))
    with session_factory() as db:
        # Acquire locks in run->job order, also used when publishing results. Candidate
        # IDs are only hints; every condition is checked again under the run lock.
        candidates = list(db.scalars(select(SandboxJob.id).where(eligible).order_by(SandboxJob.created_at).limit(20)))
        for job_id in candidates:
            row = db.get(SandboxJob, job_id)
            if row is None:
                continue
            query = select(AgentRun).where(AgentRun.id == row.run_id)
            if db.bind.dialect.name == "postgresql":
                query = query.with_for_update(skip_locked=True)
            run = db.scalar(query)
            if run is None:
                continue
            if db.bind.dialect.name == "sqlite":
                locked = db.execute(update(AgentRun).where(AgentRun.id == run.id,
                    AgentRun.version == run.version).values(version=AgentRun.version + 1),
                    execution_options={"synchronize_session": False})
                if locked.rowcount != 1:
                    db.rollback()
                    continue
            others = db.scalar(select(SandboxJob.id).where(SandboxJob.run_id == row.run_id,
                SandboxJob.id != job_id, SandboxJob.state == "running", SandboxJob.lease_expires_at >= now).limit(1))
            if others:
                continue
            old_token = row.lease_token
            token = new_id()
            result = db.execute(update(SandboxJob).where(SandboxJob.id == job_id, eligible,
                SandboxJob.attempts == row.attempts).values(state="running", lease_token=token,
                lease_expires_at=now + timedelta(seconds=lease_seconds), attempts=SandboxJob.attempts + 1,
                updated_at=now), execution_options={"synchronize_session": False})
            if result.rowcount == 1:
                db.commit()
                return JobClaim(job_id, token, old_token)
        db.rollback()
    return None


class LostJobLease(Exception):
    pass


def job_active(db, claim: JobClaim, *, renew_seconds: float | None = None) -> tuple[SandboxJob, AgentRun]:
    row = db.get(SandboxJob, claim.job_id)
    if row is None or row.state != "running" or row.lease_token != claim.token:
        raise LostJobLease()
    run = db.get(AgentRun, row.run_id)
    if (not run or run.user_id != row.user_id or run.state != "running"
            or run.lease_token != row.agent_claim_token or row.cancel_requested):
        raise LostJobLease()
    if renew_seconds is not None:
        changed = db.execute(update(SandboxJob).where(SandboxJob.id == row.id, SandboxJob.lease_token == claim.token,
            SandboxJob.state == "running", SandboxJob.cancel_requested.is_(False)).values(
            lease_expires_at=utc_now() + timedelta(seconds=renew_seconds)), execution_options={"synchronize_session": False})
        if changed.rowcount != 1:
            raise LostJobLease()
        db.commit()
    return row, run
