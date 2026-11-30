"""Deferred reproduction creation and ordinary creation share one quota lock."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event, current_thread

import pytest
from sqlalchemy import event, func, select

from app.agent.models import AgentEvent, AgentRun
from app.agent.schemas import RunCreate
from app.agent.service import create_run

from .test_agent_queue import isolated_agent_database


@pytest.mark.parametrize("commit_staged", [True, False])
def test_deferred_and_normal_creation_cannot_spend_the_same_last_run_slot(tmp_path, commit_staged):
    with isolated_agent_database(tmp_path) as factory:
        engine = factory.kw["bind"]
        with factory() as db:
            db.add_all(AgentRun(user_id="owner-one", goal=f"Existing run {index}", state="succeeded")
                       for index in range(499))
            db.commit()

        staged_ready, competing_started, release_staged = Event(), Event(), Event()
        early_count = Event()

        def before_execute(_connection, _cursor, statement, _parameters, _context, _many):
            if (current_thread().name == "quota-normal-run"
                    and statement.lstrip().upper().startswith("UPDATE USERS")):
                # This signals before SQLite blocks on the uncommitted owner write.
                competing_started.set()

        def after_execute(_connection, _cursor, statement, _parameters, _context, _many):
            upper = statement.lstrip().upper()
            if (current_thread().name == "quota-normal-run" and upper.startswith("SELECT COUNT(")
                    and "AGENT_RUNS" in upper and not release_staged.is_set()):
                # Without the common owner lock, the competitor reads 499 while
                # the staged 500th run is invisible. Fail on that stale read,
                # even if the database subsequently rejects its write upgrade.
                early_count.set()
                competing_started.set()

        def staged_creation():
            current_thread().name = "quota-staged-run"
            with factory() as db:
                run = create_run(db, "owner-one", RunCreate(goal="Frozen sources staged atomically."), commit=False)
                run_id = run.id
                assert db.in_transaction()
                assert db.scalar(select(func.count()).select_from(AgentRun).where(AgentRun.user_id == "owner-one")) == 500
                staged_ready.set()
                assert release_staged.wait(5), "Quota test did not release the deferred transaction."
                if commit_staged:
                    db.commit()
                else:
                    db.rollback()
                return run_id

        def normal_creation():
            current_thread().name = "quota-normal-run"
            with factory() as db:
                try:
                    run = create_run(db, "owner-one", RunCreate(goal="Concurrent ordinary creation."))
                    return "created", run.id
                except ValueError as exc:
                    db.rollback()
                    return "rejected", str(exc)

        event.listen(engine, "before_cursor_execute", before_execute)
        event.listen(engine, "after_cursor_execute", after_execute)
        try:
            with ThreadPoolExecutor(max_workers=2) as executor:
                staged = executor.submit(staged_creation)
                try:
                    assert staged_ready.wait(5), "Deferred creation did not reach its uncommitted boundary."
                    with factory() as observer:
                        assert observer.scalar(select(func.count()).select_from(AgentRun)) == 499
                        assert observer.scalar(select(func.count()).select_from(AgentEvent)) == 0
                    competing = executor.submit(normal_creation)
                    assert competing_started.wait(5), "Concurrent creation did not reach the owner lock."
                finally:
                    release_staged.set()
                staged_id = staged.result(timeout=10)
                status, value = competing.result(timeout=10)
                assert not early_count.is_set(), "Run quota was read before acquiring the common owner lock."
                if commit_staged:
                    assert (status, value) == ("rejected", "run_quota_exhausted")
                else:
                    assert status == "created"
        finally:
            release_staged.set()
            event.remove(engine, "before_cursor_execute", before_execute)
            event.remove(engine, "after_cursor_execute", after_execute)
        with factory() as db:
            assert db.scalar(select(func.count()).select_from(AgentRun).where(AgentRun.user_id == "owner-one")) == 500
            assert db.scalar(select(func.count()).select_from(AgentEvent)) == 1
            assert (db.get(AgentRun, staged_id) is not None) == commit_staged
            if not commit_staged:
                assert db.get(AgentRun, value) is not None


def test_unknown_owner_fails_before_any_run_or_budget_event_is_inserted(tmp_path):
    with isolated_agent_database(tmp_path) as factory:
        with factory() as db:
            with pytest.raises(ValueError, match="^not_found$"):
                create_run(db, "missing-owner", RunCreate(goal="Never inserted."), commit=False)
            assert db.scalar(select(func.count()).select_from(AgentRun)) == 0
            assert db.scalar(select(func.count()).select_from(AgentEvent)) == 0
