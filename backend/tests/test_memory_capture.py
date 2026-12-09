from __future__ import annotations

from sqlalchemy import select

from app.db import SessionLocal
from app.models import Memory, User
from app.services.memory_capture import capture_explicit_memory


def test_memory_capture_requires_explicit_remember_instruction(signed_in):
    with SessionLocal.begin() as db:
        user = db.scalar(select(User))
        assert user is not None
        assert capture_explicit_memory(db, user.id, None, "I prefer concise answers.") is None
        assert capture_explicit_memory(db, user.id, None, "Remember my password is hunter2.") is None
        assert list(db.scalars(select(Memory).where(Memory.user_id == user.id))) == []


def test_explicit_preference_is_captured_and_newer_statement_consolidates(signed_in):
    with SessionLocal.begin() as db:
        user = db.scalar(select(User))
        assert user is not None
        first = capture_explicit_memory(db, user.id, None, "Remember that I prefer Python for backend examples.")
        assert first is not None
        memory_id = first.id
        assert first.kind == "preference"
        assert first.content == "Python for backend examples"
        second = capture_explicit_memory(db, user.id, None, "Please remember I prefer Rust for systems programming.")
        assert second is not None
        assert second.id == memory_id
        assert second.content == "Rust for systems programming"
        assert second.source == "explicit_user_instruction"
        assert len(list(db.scalars(select(Memory).where(Memory.user_id == user.id)))) == 1


def test_explicit_project_memory_stays_project_scoped(signed_in):
    project_id = signed_in.post("/api/projects", json={"name": "Memory capture test"}).json()["id"]
    with SessionLocal.begin() as db:
        user = db.scalar(select(User))
        assert user is not None
        memory = capture_explicit_memory(
            db, user.id, project_id, "Remember that my project is building a satellite conjunction simulator."
        )
        assert memory is not None
        assert memory.kind == "project_fact"
        assert memory.project_id == project_id
