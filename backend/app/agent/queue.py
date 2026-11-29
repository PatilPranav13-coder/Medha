"""Database claims with fencing; expired workers cannot publish new effects."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from sqlalchemy import and_, or_, select, update

from app.agent.models import AgentRun
from app.models import new_id, utc_now


@dataclass(frozen=True)
class Claim:
    run_id: str
    token: str


def claim_next(session_factory, lease_seconds: float = 30) -> Claim | None:
    if not 1 <= lease_seconds <= 300:
        raise ValueError("invalid_lease")
    now = utc_now()
    eligible = or_(AgentRun.state == "queued", and_(AgentRun.state == "running", AgentRun.lease_expires_at < now))
    with session_factory() as db:
        query = select(AgentRun).where(eligible).order_by(AgentRun.created_at).limit(1)
        if db.bind.dialect.name == "postgresql":
            query = query.with_for_update(skip_locked=True)
        run = db.scalar(query)
        if run is None:
            return None
        token = new_id()
        result = db.execute(update(AgentRun).where(AgentRun.id == run.id, eligible,
            AgentRun.version == run.version).values(state="running", lease_token=token,
            lease_expires_at=now + timedelta(seconds=lease_seconds), started_at=run.started_at or now,
            version=AgentRun.version + 1, updated_at=now), execution_options={"synchronize_session": False})
        db.commit()
        return Claim(run.id, token) if result.rowcount == 1 else None


def heartbeat(session_factory, claim: Claim, lease_seconds: float = 30) -> bool:
    with session_factory() as db:
        result = db.execute(update(AgentRun).where(AgentRun.id == claim.run_id,
            AgentRun.lease_token == claim.token, AgentRun.state == "running").values(
            lease_expires_at=utc_now() + timedelta(seconds=lease_seconds)),
            execution_options={"synchronize_session": False})
        db.commit()
        return result.rowcount == 1


class LostLease(Exception):
    pass


def fenced_run(db, claim: Claim) -> AgentRun:
    # The conditional write also acquires SQLite's writer lock. It precedes every
    # completion/step/event write so a cancelled or replaced worker cannot win later.
    result = db.execute(update(AgentRun).where(AgentRun.id == claim.run_id,
        AgentRun.lease_token == claim.token, AgentRun.state == "running").values(
        version=AgentRun.version + 1, updated_at=utc_now()), execution_options={"synchronize_session": False})
    if result.rowcount != 1:
        db.rollback()
        raise LostLease()
    db.expire_all()
    return db.get(AgentRun, claim.run_id)
