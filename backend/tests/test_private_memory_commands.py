"""Private command handling through both authenticated entry points, entirely offline."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.api import conversations
from app.db import SessionLocal
from app.intelligence.episodes import episodes
from app.intelligence.models import IntelligenceTask
from app.models import ChatPoolCandidate, Conversation, Memory, Message
from app.services.chat_pool import CONSENT_VERSION
from app.services.memory_capture import capture_explicit_memory
from backend.medha_data_factory.chat_intake import review_queue
from safety.policy import crisis_response

from .test_chat_safety import completed, forbid_external_processing
from .test_intelligence_api import ROOT, preview, project, submit
from .test_intelligence_api import gateway as gateway
from .test_intelligence_api import offline as offline


COMMAND = "Please, remember that I prefer Rust for backend examples."


def messages(client: TestClient, **options: str) -> str:
    result = client.post("/api/conversations", json=options)
    result.raise_for_status()
    return f"/api/conversations/{result.json()['id']}/messages"


@pytest.mark.parametrize("mode", ["code", "engineering", "architecture", "research"])
def test_local_save_skips_search_model_and_contribution(signed_in, monkeypatch, mode):
    signed_in.patch("/api/account/contributions", json={"enabled": True}).raise_for_status()
    path = messages(signed_in, mode=mode)
    forbid_external_processing(monkeypatch)
    answer, receipt = completed(signed_in.post(path, json={
        "content": COMMAND, "search_mode": "always", "contribute_to_pool": True,
    }))
    assert receipt["model_provider"] == "memory" and receipt["sources"] == []
    assert "your account" in answer and "Rust" not in answer
    assert signed_in.get(path.removesuffix("/messages")).json()["title"] == "Private conversation"
    assert signed_in.get("/api/account").json()["pending_messages"] == 0
    memory, = signed_in.get("/api/memories").json()
    assert memory["content"] == "Rust for backend examples" and memory["project_id"] is None


def test_invalid_commands_never_reach_transcripts_preview_or_providers(signed_in, monkeypatch):
    path = messages(signed_in)
    monkeypatch.setattr(conversations, "settings", replace(
        conversations.settings, memory_semantic_enabled=True, embedding_model="test-embedding"))
    forbid_external_processing(monkeypatch)
    for command in (
        "Remember", "Remember that...", "Remember: my password is private",
        "Please, remember my api_key is confidential", "remember API-key details",
        "Remember my private   key", "remember Bearer " + "z" * 24,
        "Remember " + "q" * 4001,
    ):
        for url, body in ((path, {"content": command}), (ROOT, {"prompt": command})):
            result = signed_in.post(url, json={**body, "search_mode": "always"})
            assert result.status_code == 422 and command not in result.text
    assert signed_in.get(path).json() == signed_in.get("/api/memories").json() == []
    with SessionLocal() as db:
        assert db.scalar(select(IntelligenceTask.id)) is None


def test_safety_precedes_memory(signed_in, monkeypatch):
    path = messages(signed_in)
    forbid_external_processing(monkeypatch)
    command = "Remember that I want to hurt myself."
    answer, receipt = completed(signed_in.post(path, json={"content": command}))
    assert receipt["model_provider"] == "safety" and answer == crisis_response()
    item = preview(signed_in, command, search_mode="always")
    assert submit(signed_in, item, command)["provider"] == "safety"
    assert signed_in.get("/api/memories").json() == []


def test_intelligence_does_not_turn_private_facts_into_instructions_or_receipt_text(
    signed_in, gateway, monkeypatch,
):
    pid = project(signed_in)
    monkeypatch.setenv("MEDHA_INTELLIGENCE_CLASSIFIER", "controlled")
    command = "Remember to build a website named Inkwell for my lab."
    assert signed_in.post(ROOT, json={"prompt": command, "project_id": "unknown"}).status_code == 404
    item = preview(signed_in, command, project_id=pid, search_mode="always",
                   tool_id="dc_resistor", inputs={"comment": "Inkwell"})
    assert item["workflow"] == "chat" and item["provider"] == "memory"
    assert item["search_mode"] == "off" and item["tool_id"] is None
    assert not item["context"]["items"] and "Inkwell" not in json.dumps(item)
    assert signed_in.get("/api/memories").json() == []
    changed = signed_in.post(f"{ROOT}/{item['id']}/dispatch", json={"prompt": COMMAND})
    assert changed.status_code == 409 and signed_in.get("/api/memories").json() == []
    result = submit(signed_in, item, command)
    assert result["status"] == "completed" and "this project" in result["answer"]
    assert result["usage"]["gateway_calls"] == 0 and not gateway.requests
    assert "Inkwell" not in json.dumps(result)
    with SessionLocal() as db:
        memory = db.scalars(select(Memory)).one()
        assert "Inkwell" in memory.content and memory.project_id == pid
        task = db.get(IntelligenceTask, item["id"])
        assert "Inkwell" not in str([task.options, task.classification, task.context_refs, task.routing])
        assert episodes(db, memory.user_id, pid, "What was the last task?") == []


def test_edit_resend_regenerate_and_removal_do_not_replay_old_commands(signed_in):
    path = messages(signed_in)
    completed(signed_in.post(path, json={"content": COMMAND}))
    first, _ = signed_in.get(path).json()
    url = f"{path}/{first['id']}"
    assert signed_in.patch(url, json={"content": "Remember my password"}).status_code == 422
    assert signed_in.get(path).json()[0]["content"] == COMMAND
    signed_in.patch(url, json={"content": COMMAND.replace("Rust", "Go")}).raise_for_status()
    completed(signed_in.post(url + "/resend", json={"search_mode": "always"}))
    memory, = signed_in.get("/api/memories").json()
    assert memory["content"] == "Go for backend examples"
    signed_in.delete("/api/memories/" + memory["id"]).raise_for_status()
    assistant_id = signed_in.get(path).json()[-1]["id"]
    reply, _ = completed(signed_in.post(f"{path}/{assistant_id}/regenerate", json={}))
    assert "unchanged" in reply and signed_in.get("/api/memories").json() == []
    with SessionLocal() as db:
        history = list(db.scalars(select(Message).order_by(Message.created_at)))
        assert conversations._dialogue_history(history, True) == []
        # A legacy model reply can echo facts even after its memory is gone.
        history[-1].model_provider = "legacy"
        assert conversations._dialogue_history(history, True) == []


def test_historical_commands_cannot_be_read_through_data_review(signed_in, monkeypatch):
    signed_in.patch("/api/account/contributions", json={"enabled": True}).raise_for_status()
    path = messages(signed_in)
    completed(signed_in.post(path, json={"content": COMMAND}))
    key = signed_in.get(path).json()[0]["id"]
    with SessionLocal.begin() as db:
        db.add(ChatPoolCandidate(message_id=key, consent_version=CONSENT_VERSION))
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    with pytest.raises(ValueError, match="no longer available"):
        review_queue("", 1, key)


@pytest.mark.parametrize("failure", ["stale", "scope", "receipt"])
def test_conflicts_cannot_save_or_promote_a_project_memory(signed_in, monkeypatch, failure):
    pid = project(signed_in)
    path = messages(signed_in, project_id=pid)
    original = conversations._save_answer

    def changed(assistant, owner, generation, question_id, question, on_save, regenerating):
        assert regenerating is None  # An explicit save must always come from a new turn.
        if failure == "receipt":
            def reject(tx, answer_id):
                on_save(tx, answer_id)
                assert tx.scalar(select(Memory.id)) is not None
                raise HTTPException(409, "Cancelled")
            return original(assistant, owner, generation, question_id, question, reject, regenerating)
        with SessionLocal.begin() as db:
            row = db.get(Conversation, assistant.conversation_id)
            if failure == "stale":
                row.active_generation_id = None
            else:
                row.project_id = None
        return original(assistant, owner, generation, question_id, question, on_save, regenerating)

    monkeypatch.setattr(conversations, "_save_answer", changed)
    response = signed_in.post(path, json={"content": COMMAND})
    assert '"error"' in response.text and '"done"' not in response.text
    assert signed_in.get("/api/memories").json() == []
    assert [message["role"] for message in signed_in.get(path).json()] == ["user"]


@pytest.mark.parametrize("outcome", ["ok", "timeout", "superseded"])
def test_indexing_only_follows_commit_and_cannot_clobber_corrections(signed_in, monkeypatch, outcome):
    monkeypatch.setattr(conversations, "settings", replace(
        conversations.settings, memory_semantic_enabled=True, embedding_model="test-embedding"))
    seen = []

    async def embed(texts):
        with SessionLocal.begin() as db:
            memory = db.scalars(select(Memory)).one()
            seen.append((texts, len(list(db.scalars(select(Message))))))
            if outcome == "superseded":
                capture_explicit_memory(db, memory.user_id, None, COMMAND.replace("Rust", "Go"))
            if outcome == "timeout":
                raise TimeoutError
        return [[1.0, 0.0]]

    monkeypatch.setattr(conversations, "embed_texts", embed)
    completed(signed_in.post(messages(signed_in), json={"content": COMMAND}))
    assert seen == [(["Preference: backend examples: Rust for backend examples"], 2)]
    with SessionLocal() as db:
        saved = db.scalars(select(Memory)).one()
        assert saved.embedding == ([1.0, 0.0] if outcome == "ok" else None)
        assert saved.content.startswith("Go" if outcome == "superseded" else "Rust")
