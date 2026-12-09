from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from app.db import SessionLocal
from app.models import Memory, Project, User
from app.services.retrieval import retrieve_memories


def test_memory_retrieval_is_project_scoped_and_ignores_expired_records(signed_in):
    with SessionLocal.begin() as db:
        user = db.scalar(select(User))
        assert user is not None
        project_one = Project(user_id=user.id, name="Orbital lab", description="", instructions="")
        project_two = Project(user_id=user.id, name="Battery lab", description="", instructions="")
        db.add_all([project_one, project_two])
        db.flush()
        global_memory = Memory(user_id=user.id, label="Collision avoidance", content="Orbital collision avoidance uses conjunction analysis",
                               importance=4, kind="semantic", confidence=0.98, source="user")
        local_memory = Memory(user_id=user.id, project_id=project_one.id, label="Orbital project",
                              content="Orbital collision analysis uses covariance screening", importance=5)
        other_project_memory = Memory(user_id=user.id, project_id=project_two.id, label="Orbital collision",
                                      content="Orbital collision battery project notes", importance=5)
        expired_memory = Memory(user_id=user.id, label="Old collision plan", content="Orbital collision retired plan",
                                importance=5, valid_until=datetime.now(timezone.utc) - timedelta(days=1))
        db.add_all([global_memory, local_memory, other_project_memory, expired_memory])
        db.flush()
        project_one_id, project_two_id = project_one.id, project_two.id
        global_id, local_id = global_memory.id, local_memory.id

    with SessionLocal() as db:
        selected = retrieve_memories(db, user.id, project_one_id, "orbital collision analysis", limit=8)
        selected_ids = {item.id for item in selected}
        assert global_id in selected_ids and local_id in selected_ids
        assert other_project_memory.id not in selected_ids
        assert expired_memory.id not in selected_ids

        general = retrieve_memories(db, user.id, None, "orbital collision", limit=8)
        assert all(item.project_id is None for item in general)
        assert project_two_id not in {item.project_id for item in general}


def test_memory_retrieval_has_a_hard_candidate_and_result_cap(signed_in):
    with SessionLocal.begin() as db:
        user = db.scalar(select(User))
        assert user is not None
        for index in range(24):
            db.add(Memory(user_id=user.id, label=f"Orbital result {index}",
                          content=f"Orbital collision research result {index}", importance=(index % 5) + 1))
        db.flush()
        results = retrieve_memories(db, user.id, None, "orbital collision", limit=100)
        assert len(results) <= 12


def test_memory_api_accepts_and_returns_validated_metadata(signed_in):
    response = signed_in.post("/api/memories", json={
        "label": "Research preference",
        "content": "Prefer reproducible experiments with recorded assumptions.",
        "kind": "preference",
        "importance": 5,
        "confidence": 0.95,
        "source": "user",
    })
    assert response.status_code == 201
    memory = response.json()
    assert memory["kind"] == "preference"
    assert memory["importance"] == 5
    assert memory["confidence"] == 0.95
    assert memory["source"] == "user"
    assert signed_in.get("/api/memories").json()[0]["id"] == memory["id"]


def test_memory_api_rejects_invalid_importance_and_kind(signed_in):
    base = {"label": "Invalid", "content": "Do not persist this."}
    assert signed_in.post("/api/memories", json={**base, "importance": 9}).status_code == 422
    assert signed_in.post("/api/memories", json={**base, "kind": "secret-system-prompt"}).status_code == 422



def test_semantic_memory_ranking_uses_vectors_only_with_matching_model(signed_in):
    from app.core.config import settings
    with SessionLocal.begin() as db:
        user = db.scalar(select(User))
        assert user is not None
        lexical = Memory(user_id=user.id, label="Unrelated note", content="Completely different wording",
                         importance=3, embedding=[0.0, 1.0, 0.0], embedding_model=settings.embedding_model)
        semantic = Memory(user_id=user.id, label="Vector match", content="Different words entirely",
                          importance=3, embedding=[1.0, 0.0, 0.0], embedding_model=settings.embedding_model)
        stale_model = Memory(user_id=user.id, label="Stale vector", content="Different words",
                             importance=5, embedding=[1.0, 0.0, 0.0], embedding_model="old-embedding-model")
        db.add_all([lexical, semantic, stale_model])
        db.flush()
        semantic_id = semantic.id
        stale_id = stale_model.id

    with SessionLocal() as db:
        selected = retrieve_memories(db, user.id, None, "query with no lexical overlap",
                                     limit=3, query_embedding=[1.0, 0.0, 0.0])
        assert selected[0].id == semantic_id
        assert stale_id in {item.id for item in selected}  # stale vector is ignored, not deleted.


def test_chat_remember_instruction_persists_memory_before_answer(signed_in, monkeypatch):
    from collections.abc import AsyncIterator
    from app.api import conversations

    async def fake_stream(_messages, _model, on_usage=None) -> AsyncIterator[str]:
        yield "I will remember that."

    monkeypatch.setattr(conversations, "stream_chat", fake_stream)
    conversation = signed_in.post("/api/conversations", json={"title": "Memory capture"}).json()
    response = signed_in.post(
        f"/api/conversations/{conversation['id']}/messages",
        json={"content": "Remember that I prefer Rust for systems programming.", "web_search": False},
    )
    assert response.status_code == 200
    memories = signed_in.get("/api/memories").json()
    assert any(item["kind"] == "preference" and item["content"] == "Rust for systems programming"
               for item in memories)
