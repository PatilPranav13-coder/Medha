"""Cross-path quota serialization using real transactions and fake execution."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event, current_thread

from app.agent import router as agent_api
from app.agent.models import AgentRun
from app.db import SessionLocal, engine
from app.models import Artifact, User
from app.reproduction import router as reproduction_api
from app.reproduction import service
from app.studio import router as studio
from app.studio.service import create_state, encode_state
from fastapi import HTTPException
from sqlalchemy import event, func, select

from .test_reproduction_api import create, inputs
from .test_reproduction_verifier import complete_reproduction_fixture, enable_worker_fixtures


def test_publication_and_template_creation_cannot_spend_the_same_last_app_slot(signed_in, monkeypatch, tmp_path):
    for module in (agent_api, reproduction_api, service):
        monkeypatch.setattr(module, "settings", replace(module.settings, agent_enabled=True, sandbox_enabled=True))
    enable_worker_fixtures(monkeypatch)
    with agent_api._rate_lock:
        agent_api._rate_windows.clear()
    body = inputs(signed_in)
    result = create(signed_in, body)
    run_id = result["run"]["id"]
    with SessionLocal() as db:
        run = db.get(AgentRun, run_id)
        owner, contract = run.user_id, run.flags["reproduction"]
    complete_reproduction_fixture(SessionLocal, tmp_path / "workspace", run_id, contract)
    with SessionLocal() as db:
        assert db.get(AgentRun, run_id).state == "succeeded"
        state = encode_state(create_state("Existing tracker", "A private experiment tracker"))
        for index in range(19):
            db.add(Artifact(user_id=owner, project_id=body["project_id"], name=f"Existing {index}",
                            kind="studio_project", content=state))
        db.commit()

    publisher_locked, studio_started, release_publisher = Event(), Event(), Event()
    early_count = Event()

    def before_execute(_connection, _cursor, statement, _parameters, _context, _many):
        if current_thread().name == "quota-studio" and statement.lstrip().upper().startswith("UPDATE USERS"):
            # This executes before SQLite blocks at the publisher's write lock.
            studio_started.set()

    def after_execute(_connection, _cursor, statement, _parameters, _context, _many):
        upper = statement.lstrip().upper()
        if current_thread().name == "quota-publisher" and upper.startswith("UPDATE USERS"):
            publisher_locked.set()
            assert release_publisher.wait(5), "quota test did not release the publisher"
        elif current_thread().name == "quota-studio" and upper.startswith("SELECT COUNT("):
            if not release_publisher.is_set():
                # Removing the shared lock permits this stale quota read. Wake
                # the test so it fails on behavior rather than hanging.
                early_count.set()
                studio_started.set()

    def publish():
        current_thread().name = "quota-publisher"
        with SessionLocal() as db:
            return service.publish(db, owner, run_id).id

    def template():
        current_thread().name = "quota-studio"
        with SessionLocal() as db:
            try:
                created = studio.create_app(body["project_id"],
                    studio.CreateApp(name="Concurrent tracker", brief="Track the next private experiment"),
                    user=db.get(User, owner), db=db)
                return 201, created["id"]
            except HTTPException as exc:
                db.rollback()
                return exc.status_code, exc.detail

    event.listen(engine, "before_cursor_execute", before_execute)
    event.listen(engine, "after_cursor_execute", after_execute)
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            published = executor.submit(publish)
            try:
                assert publisher_locked.wait(5), "publication did not acquire the shared owner lock"
                created = executor.submit(template)
                assert studio_started.wait(5), "template creation did not reach the contested quota boundary"
            finally:
                release_publisher.set()
            assert published.result(timeout=10) == run_id
            status, detail = created.result(timeout=10)
            assert status == 409 and "20-app" in detail
            assert not early_count.is_set(), "Studio read quota before holding the common owner lock"
    finally:
        release_publisher.set()
        event.remove(engine, "before_cursor_execute", before_execute)
        event.remove(engine, "after_cursor_execute", after_execute)
    with SessionLocal() as db:
        assert db.scalar(select(func.count()).select_from(Artifact).where(
            Artifact.user_id == owner, Artifact.kind == "studio_project")) == 20
        assert db.scalar(select(func.count()).select_from(Artifact).where(
            Artifact.user_id == owner, Artifact.kind == "reproduction_result")) == 1
