"""Durable queue claims and fencing against competing SQLite sessions."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import timedelta
from threading import Barrier

import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker

from app.agent.models import AgentRun
from app.agent.queue import Claim, LostLease, claim_next, fenced_run, heartbeat
from app.agent.schemas import RunCreate
from app.agent.service import control_run, create_run
from app.models import Base, User, utc_now


@contextmanager
def isolated_agent_database(tmp_path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'agent-test.db'}",
        connect_args={"check_same_thread": False, "timeout": 15},
    )

    @event.listens_for(engine, "connect")
    def foreign_keys(connection, _record):
        connection.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    factory = sessionmaker(engine, expire_on_commit=False)
    with factory() as db:
        db.add_all([
            User(id="owner-one", email="owner-one@example.invalid", password_hash="unusable-test-hash"),
            User(id="owner-two", email="owner-two@example.invalid", password_hash="unusable-test-hash"),
        ])
        db.commit()
    try:
        yield factory
    finally:
        engine.dispose()


@pytest.fixture
def database(tmp_path):
    with isolated_agent_database(tmp_path) as factory:
        yield factory


def new_run(factory, **changes):
    with factory() as db:
        return create_run(db, "owner-one", RunCreate(goal="Complete the fixture task.", **changes)).id


def expire_claim(factory, claim):
    with factory() as db:
        row = db.get(AgentRun, claim.run_id)
        row.lease_expires_at = utc_now() - timedelta(seconds=1)
        db.commit()


def test_claim_is_durable_and_live_run_cannot_be_claimed_twice(database):
    run_id = new_run(database)
    claim = claim_next(database, lease_seconds=30)
    assert claim.run_id == run_id
    with database() as db:
        row = db.get(AgentRun, run_id)
        assert row.state == "running"
        assert row.lease_token == claim.token
        assert row.lease_expires_at is not None
        assert row.started_at is not None
    assert claim_next(database) is None
    assert heartbeat(database, claim, lease_seconds=30)


@pytest.mark.parametrize("state", [
    "paused", "waiting_approval", "succeeded", "failed", "cancelled", "budget_exhausted",
])
def test_queue_does_not_claim_paused_waiting_or_terminal_runs(database, state):
    run_id = new_run(database)
    with database() as db:
        run = db.get(AgentRun, run_id)
        run.state = state
        run.lease_expires_at = utc_now() - timedelta(days=1)
        db.commit()
    assert claim_next(database) is None
    with database() as db:
        assert db.get(AgentRun, run_id).state == state


def test_expired_lease_is_reclaimed_with_new_fencing_token(database):
    run_id = new_run(database)
    old = claim_next(database)
    with database() as db:
        original_start = db.get(AgentRun, run_id).started_at
    expire_claim(database, old)
    replacement = claim_next(database)
    assert replacement.run_id == old.run_id
    assert replacement.token != old.token
    assert not heartbeat(database, old)
    with database() as db:
        with pytest.raises(LostLease):
            fenced_run(db, old)
    assert heartbeat(database, replacement)
    with database() as db:
        run = fenced_run(db, replacement)
        assert run.started_at == original_start
        assert run.lease_token == replacement.token
        db.commit()


@pytest.mark.parametrize("action,expected_state", [("cancel", "cancelled"), ("pause", "paused")])
def test_owner_control_immediately_fences_current_worker(database, action, expected_state):
    run_id = new_run(database)
    claim = claim_next(database)
    with database() as db:
        control_run(db, "owner-one", run_id, action)
    assert not heartbeat(database, claim)
    with database() as db:
        with pytest.raises(LostLease):
            fenced_run(db, claim)
        assert db.get(AgentRun, run_id).state == expected_state


def test_fencing_tokens_cannot_be_used_for_a_different_run(database):
    first_id, second_id = new_run(database), new_run(database)
    first, second = claim_next(database), claim_next(database)
    assert {first.run_id, second.run_id} == {first_id, second_id}
    mixed = Claim(first.run_id, second.token)
    assert not heartbeat(database, mixed)
    with database() as db:
        with pytest.raises(LostLease):
            fenced_run(db, mixed)


def test_competing_workers_claim_a_single_run_once(database):
    run_id = new_run(database)
    barrier = Barrier(12)

    def compete(_index):
        barrier.wait(timeout=10)
        return claim_next(database)

    with ThreadPoolExecutor(max_workers=12) as workers:
        results = list(workers.map(compete, range(12)))
    successful = [claim for claim in results if claim is not None]
    assert len(successful) == 1
    assert successful[0].run_id == run_id


def test_competing_workers_never_duplicate_claims_and_queue_can_be_drained(database):
    expected_ids = {new_run(database) for _ in range(16)}
    barrier = Barrier(8)

    def compete(_index):
        barrier.wait(timeout=10)
        return [claim for _ in range(4) if (claim := claim_next(database)) is not None]

    with ThreadPoolExecutor(max_workers=8) as workers:
        batches = list(workers.map(compete, range(8)))
    claims = [claim for batch in batches for claim in batch]
    while (claim := claim_next(database)) is not None:
        claims.append(claim)
    assert len(claims) == len(expected_ids)
    assert {claim.run_id for claim in claims} == expected_ids
    assert len({claim.token for claim in claims}) == len(expected_ids)
    with database() as db:
        assert set(db.scalars(select(AgentRun.state))) == {"running"}


@pytest.mark.parametrize("lease_seconds", [0, -1, 301])
def test_invalid_claim_lease_is_rejected_before_mutation(database, lease_seconds):
    run_id = new_run(database)
    with pytest.raises(ValueError, match="invalid_lease"):
        claim_next(database, lease_seconds=lease_seconds)
    with database() as db:
        assert db.get(AgentRun, run_id).state == "queued"


def test_uncommitted_worker_checkpoint_rolls_back_with_the_fence(database):
    run_id = new_run(database)
    claim = claim_next(database)
    with database() as db:
        before = db.get(AgentRun, run_id).version
    with database() as db:
        run = fenced_run(db, claim)
        run.partial_report = "This transaction never completed."
        db.flush()
    with database() as db:
        run = db.get(AgentRun, run_id)
        assert run.version == before
        assert run.partial_report == ""
