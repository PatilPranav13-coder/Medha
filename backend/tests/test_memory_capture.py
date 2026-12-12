from __future__ import annotations

from dataclasses import replace

import pytest
from sqlalchemy import select

from app.api import conversations
from app.db import SessionLocal
from app.models import Conversation, Memory, Message, User, utc_now
from app.services.generation_capacity import ModelBusy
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
        first.embedding = [1.0, 0.0]
        first.embedding_model = "test-embedding"
        second = capture_explicit_memory(db, user.id, None, "Please remember I prefer Rust for backend examples.")
        assert second is not None
        assert second.id == memory_id
        assert second.content == "Rust for backend examples"
        assert second.embedding is None and second.embedding_model is None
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


@pytest.mark.parametrize("reject", ["prompt", "capacity", "conflict"])
def test_rejected_chat_turn_does_not_save_a_memory(signed_in, monkeypatch, reject):
    path = _chat_path(signed_in)
    content = "Remember that I prefer Python for backend examples."
    if reject == "prompt":
        content = "Remember that our trial name is " + "界" * 3000
        status = 422
    elif reject == "capacity":
        async def busy(_receive):
            raise ModelBusy()

        monkeypatch.setattr(conversations.generation_capacity, "acquire", busy)
        status = 503
    else:
        acquire = conversations.generation_capacity.acquire

        async def concurrent_change(receive):
            with SessionLocal.begin() as db:
                conversation = db.scalars(select(Conversation)).one()
                conversation.updated_at = utc_now()
            return await acquire(receive)

        monkeypatch.setattr(conversations.generation_capacity, "acquire", concurrent_change)
        status = 409

    assert signed_in.post(path, json={"content": content}).status_code == status
    assert signed_in.get(path).json() == []
    assert signed_in.get("/api/memories").json() == []


def test_regenerating_an_old_answer_does_not_restore_an_old_memory(signed_in, monkeypatch):
    monkeypatch.setattr(conversations, "stream_chat", _fake_stream)
    path = _chat_path(signed_in)
    signed_in.post(path, json={"content": "Remember that I prefer Python for backend examples."}).raise_for_status()
    assistant_id = signed_in.get(path).json()[-1]["id"]
    signed_in.post(
        _chat_path(signed_in), json={"content": "Remember that I prefer Rust for backend examples."}
    ).raise_for_status()

    response = signed_in.post(f"{path}/{assistant_id}/regenerate", json={})
    assert '"done": true' in response.text
    assert [item["content"] for item in signed_in.get("/api/memories").json()] == ["Rust for backend examples"]


def test_late_embedding_cannot_overwrite_a_newer_memory(signed_in, monkeypatch):
    monkeypatch.setattr(conversations, "stream_chat", _fake_stream)
    monkeypatch.setattr(conversations, "settings", replace(
        conversations.settings, memory_semantic_enabled=True, embedding_model="test-embedding",
    ))

    async def embed(texts):
        if texts[0].startswith("Preference:"):
            with SessionLocal.begin() as db:
                user = db.scalar(select(User))
                memory = capture_explicit_memory(db, user.id, None, "Remember I prefer Rust for backend examples.")
                memory.embedding = [0.0, 1.0]
                memory.embedding_model = "test-embedding"
            return [[1.0, 0.0]]
        return []

    monkeypatch.setattr(conversations, "embed_texts", embed)
    response = signed_in.post(
        _chat_path(signed_in), json={"content": "Remember that I prefer Python for backend examples."}
    )
    assert '"done": true' in response.text
    with SessionLocal() as db:
        memory = db.scalars(select(Memory)).one()
        assert memory.content == "Rust for backend examples"
        assert memory.embedding == [0.0, 1.0]


def test_embedding_is_saved_only_after_the_chat_turn_is_committed(signed_in, monkeypatch):
    monkeypatch.setattr(conversations, "stream_chat", _fake_stream)
    monkeypatch.setattr(conversations, "settings", replace(
        conversations.settings, memory_semantic_enabled=True, embedding_model="test-embedding",
    ))
    content = "Remember that I prefer Rust for backend examples."

    async def embed(texts):
        if texts == [content]:
            return []
        with SessionLocal() as db:
            memory = db.scalars(select(Memory)).one()
            assert memory.content == "Rust for backend examples"
            assert db.scalars(select(Message).where(Message.role == "user")).one().content == content
        return [[1.0, 0.0]]

    monkeypatch.setattr(conversations, "embed_texts", embed)
    response = signed_in.post(_chat_path(signed_in), json={"content": content})
    assert '"done": true' in response.text
    with SessionLocal() as db:
        memory = db.scalars(select(Memory)).one()
        assert memory.embedding == [1.0, 0.0]
        assert memory.embedding_model == "test-embedding"


def _chat_path(client):
    conversation = client.post("/api/conversations", json={"mode": "code"}).raise_for_status().json()
    return f"/api/conversations/{conversation['id']}/messages"


async def _fake_stream(_messages, _name, on_usage=None):
    yield "Recorded."
