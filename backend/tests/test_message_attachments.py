"""Authorization and integrity at the point a cited answer is saved and reopened."""
from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import timedelta
from hashlib import sha256

import pytest
from app.api import conversations
from app.db import SessionLocal
from app.models import Conversation, Document, DocumentChunk, Message, MessageAttachment, Project, User
from app.services.chat_evidence import number_sources
from app.services.message_attachments import AttachmentMismatch, attachment_receipts, record_attachments
from app.services.retrieval import retrieve_context
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

from . import signup_details
from .test_grounded_chat import PASSAGE, forbid_model, offline


@pytest.fixture
def evidence(client):
    with SessionLocal() as db:
        owner = User(email="reader@example.org", password_hash="fixture")
        other = User(email="elsewhere@example.org", password_hash="fixture")
        project = Project(user=owner, name="Measurements")
        sibling = Project(user=owner, name="Other project")
        conversation = Conversation(user=owner, project=project)
        db.add_all([conversation, sibling, other])
        db.flush()
        text = "Capacitor Δ " * 110
        document = Document(
            user_id=owner.id, project=project, filename="observations.pdf", extension="pdf",
            size_bytes=len(text.encode()), extracted_text=text,
        )
        chunk = DocumentChunk(
            document=document, user_id=owner.id, project_id=project.id, chunk_index=2, page_number=6, content=text,
        )
        db.add(chunk)
        db.flush()
        hits = asyncio.run(retrieve_context(db, owner.id, project.id, "Capacitor", use_semantic=False))
        sources = number_sources([{**hits[0], "kind": "project file"}], [
            {"url": "https://example.org/study", "title": "Web", "kind": "web", "document_id": document.id},
        ])
        reply = Message(conversation=conversation, role="assistant", content="Measured [1]. Reference [2].",
                        sources=sources)
        db.add(reply)
        db.flush()
        yield db, conversation, reply, chunk, other.id, sibling.id


def test_only_live_owner_scoped_passage_can_supply_a_receipt(evidence):
    db, chat, reply, chunk, other, sibling = evidence
    owner = chat.user_id
    assert len(reply.sources[0]["snippet"]) == 1200 < len(chunk.content)
    with pytest.raises(AttachmentMismatch):
        record_attachments(db, reply, other)
    record_attachments(db, reply, owner)
    db.flush()
    saved = db.scalars(select(MessageAttachment)).one()
    assert saved.chunk_id == chunk.id
    expected = [{
        "message_id": reply.id, "document_id": chunk.document_id, "source_number": 1,
        "filename": "observations.pdf", "chunk": 3, "page": 6, "sha256": sha256(chunk.content.encode()).hexdigest(),
    }]
    assert attachment_receipts(db, chat, owner) == expected
    assert attachment_receipts(db, chat, other) == []

    # Change one fact at a time. Neither a valid old digest nor a valid foreign
    # key permits a changed or re-parented passage to be presented as current.
    for item, field, value in (
        (chat, "user_id", other), (chat.project, "user_id", other), (chat, "project_id", sibling),
        (chunk.document, "user_id", other), (chunk.document, "project_id", sibling),
        (chunk, "user_id", other), (chunk, "project_id", sibling),
        (chunk, "page_number", 3), (chunk, "chunk_index", 0), (chunk, "content", chunk.content + "x"),
        (chunk.document, "filename", "replacement.pdf"), (reply, "role", "user"),
        (reply, "content", "No citation."), (reply, "sources", []),
    ):
        previous = getattr(item, field)
        setattr(item, field, value)
        db.flush()
        assert attachment_receipts(db, chat, owner) == [], field
        if field != "sources":
            with pytest.raises(AttachmentMismatch):
                record_attachments(db, reply, owner)
        setattr(item, field, previous)
        db.flush()
    assert attachment_receipts(db, chat, owner) == expected
    saved.sha256 = "0" * 64
    db.flush()
    assert attachment_receipts(db, chat, owner) == []


def test_malformed_private_snapshot_cannot_become_a_reference(evidence):
    db, chat, reply, chunk, *_ = evidence
    source, public = reply.sources
    for field, value in (
        ("n", True), ("n", 0), ("n", 10000), ("n", 3), ("document_id", []), ("document_id", "another"),
        ("document_id", "bad\0id"),
        ("passage_sha256", "0" * 64), ("snippet", chunk.content), ("title", "Changed"),
        ("reader_path", source["reader_path"] + "&other=1"), ("url", None),
        ("url", source["url"] + "#3"), ("url", "https://example.org/3"),
    ):
        reply.sources = [{**source, field: value}, public]
        db.flush()
        with pytest.raises(AttachmentMismatch):
            record_attachments(db, reply, chat.user_id)
    reply.sources = [source, source]
    db.flush()
    with pytest.raises(AttachmentMismatch):
        record_attachments(db, reply, chat.user_id)
    reply.sources = [{key: value for key, value in source.items() if key != "document_id"}, public]
    db.flush()
    record_attachments(db, reply, chat.user_id)
    db.flush()
    assert db.scalar(select(MessageAttachment)) is None


@pytest.mark.parametrize("remove", [Message, Document, Conversation])
def test_receipts_disappear_with_their_authority(evidence, remove):
    db, chat, reply, chunk, *_ = evidence
    record_attachments(db, reply, chat.user_id)
    db.flush()
    assert db.scalar(select(MessageAttachment)) is not None
    db.execute(delete(remove))
    assert db.scalar(select(MessageAttachment)) is None


def test_only_latest_hundred_references_returned(evidence):
    db, chat, reply, chunk, *_ = evidence
    messages = [
        Message(conversation=chat, role="assistant", content=reply.content, sources=reply.sources,
                created_at=reply.created_at + timedelta(seconds=i + 1))
        for i in range(101)
    ]
    db.add_all(messages)
    db.flush()
    db.add_all([
        MessageAttachment(message_id=m.id, source_number=1, chunk_id=chunk.id, sha256=m.sources[0]["passage_sha256"])
        for m in messages
    ])
    db.flush()
    recent = attachment_receipts(db, chat, chat.user_id)
    assert [r["message_id"] for r in recent] == [m.id for m in reversed(messages[-100:])]


def _chat(client: TestClient) -> str:
    project = client.post("/api/projects", json={"name": "Circuit tests"}).raise_for_status().json()["id"]
    client.post(f"/api/projects/{project}/documents", files={"file": ("lab.txt", PASSAGE.encode())}).raise_for_status()
    chat = client.post("/api/conversations", json={"mode": "research", "project_id": project}).raise_for_status()
    return f"/api/conversations/{chat.json()['id']}"


def test_chat_context_tracks_only_current_reply(signed_in, monkeypatch):
    offline(monkeypatch)
    monkeypatch.setattr(conversations, "stream_chat", forbid_model)
    path = _chat(signed_in)
    messages = path + "/messages"
    signed_in.post(messages, json={"content": "What energy did the capacitor retain?"}).raise_for_status()
    first = signed_in.get(messages).json()[-1]
    for action in ("regenerate", "resend"):
        history = signed_in.get(messages).json()
        target = history[-1] if action == "regenerate" else history[0]
        signed_in.post(f"{messages}/{target['id']}/{action}", json={}).raise_for_status()
        reply = signed_in.get(messages).json()[-1]
        receipt, = signed_in.get(path + "/context").raise_for_status().json()["attachments"]
        assert reply["id"] != first["id"] and receipt["message_id"] == reply["id"]
        assert receipt["sha256"] == sha256(PASSAGE.encode()).hexdigest()
        assert receipt["chunk"] == receipt["source_number"] == 1 and receipt["page"] is None
        assert receipt["filename"] == "lab.txt"
        assert receipt["document_id"] == reply["sources"][0]["document_id"]
    other = TestClient(signed_in.app)
    other.post("/api/auth/register", json=signup_details("other@example.org", "long-private-password"))
    assert other.get(path + "/context").status_code == 404

    # Keep the marker and file intact. A changed answer can no longer
    # supply the original verified attachment to a later turn.
    with SessionLocal.begin() as db:
        db.get(Message, reply["id"]).content = "Unrelated statement [1]."
    assert signed_in.get(path + "/context").raise_for_status().json()["attachments"] == []


def test_deletion_during_generation_aborts_cited_save(signed_in, monkeypatch):
    offline(monkeypatch)
    monkeypatch.setattr(conversations, "settings", replace(conversations.settings, research_synthesis=True))

    async def generate(messages, model_name, on_usage=None):
        assert PASSAGE in messages[-1]["content"]
        with SessionLocal.begin() as db:
            db.execute(delete(Document))
        yield "Energy retained was 48 joules [1]."

    monkeypatch.setattr(conversations, "stream_chat", generate)
    path = _chat(signed_in)
    result = signed_in.post(path + "/messages", json={"content": "What energy did the capacitor retain?"})
    assert '"error":' in result.text and '"done": true' not in result.text
    assert [row["role"] for row in signed_in.get(path + "/messages").json()] == ["user"]
    assert signed_in.get(path + "/context").json()["attachments"] == []
