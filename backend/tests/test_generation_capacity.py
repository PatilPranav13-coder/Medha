"""Exercise the workspace admission boundary with isolated sessions and offline providers."""
from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session
from starlette.requests import ClientDisconnect
from starlette.types import Receive

from app.api import conversations
from app.db import SessionLocal, engine, get_db
from app.models import Conversation, User
from app.services.generation_capacity import GenerationCapacity, GenerationSlot, ModelBusy


async def silent_client() -> dict[str, str]:
    await asyncio.Event().wait()
    raise AssertionError("The test client cannot disconnect.")


def new_chat(browser: TestClient, mode: str = "code") -> str:
    result = browser.post("/api/conversations", json={"mode": mode})
    result.raise_for_status()
    return f"/api/conversations/{result.json()['id']}/messages"


def test_cancel_during_sql_claim_releases_the_eventual_commit(signed_in, monkeypatch):
    path = new_chat(signed_in)
    chat_id = path.split("/")[3]
    gate = GenerationCapacity(1, 0, 3)
    entered, finish, cleaned = Event(), Event(), Event()
    claim, abandon = conversations._claim_turn, conversations._abandon_turn

    def slow_claim(*args):
        entered.set()
        assert finish.wait(5)
        return claim(*args)

    def observe_cleanup(*args):
        abandon(*args)
        cleaned.set()

    monkeypatch.setattr(conversations, "generation_capacity", gate)
    monkeypatch.setattr(conversations, "_claim_turn", slow_claim)
    monkeypatch.setattr(conversations, "_abandon_turn", observe_cleanup)

    async def exercise():
        with SessionLocal() as db:
            conversation = db.get(Conversation, chat_id)
            owner = db.get(User, conversation.user_id)
            response = await conversations._start_turn(conversation, owner, "Hello", "code", None, "off", [], db)
        task = asyncio.create_task(response.prepare(silent_client))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            finish.set()
        assert await asyncio.to_thread(cleaned.wait, 3)

    asyncio.run(exercise())
    assert gate.occupancy == (0, 0)
    with SessionLocal() as db:
        assert db.get(Conversation, chat_id).active_generation_id is None


async def fixed_answer(*args: Any, **kwargs: Any) -> AsyncIterator[str]:
    yield "An offline answer."


def test_fifo_handoff_and_queue_limits() -> None:
    async def exercise() -> None:
        gate = GenerationCapacity(2, 2, 1)
        first = await gate.acquire(silent_client)
        second = await gate.acquire(silent_client)
        queued = [asyncio.create_task(gate.acquire(silent_client)) for _ in range(2)]
        await asyncio.sleep(0)
        assert gate.occupancy == (2, 2)
        with pytest.raises(ModelBusy):
            await gate.acquire(silent_client)
        first.release()
        assert gate.try_acquire() is None
        third = await asyncio.wait_for(queued[0], 1)
        assert not queued[1].done()
        first.release()  # A repeated cleanup must never hand out another slot.
        assert gate.occupancy == (2, 1)
        second.release()
        fourth = await asyncio.wait_for(queued[1], 1)
        third.release()
        fourth.release()
        assert gate.occupancy == (0, 0)
    asyncio.run(exercise())


def test_cancel_disconnect_timeout_and_handoff_return_queued_slots() -> None:
    async def exercise() -> None:
        gate = GenerationCapacity(1, 1, 0.02)
        holder = await gate.acquire(silent_client)
        with pytest.raises(ModelBusy):
            await gate.acquire(silent_client)
        assert gate.occupancy == (1, 0)

        async def gone() -> dict[str, str]:
            return {"type": "http.disconnect"}

        with pytest.raises(ClientDisconnect):
            await gate.acquire(gone)
        for during_handoff in (False, True):
            queued = asyncio.create_task(gate.acquire(silent_client))
            await asyncio.sleep(0)
            assert gate.occupancy == (1, 1)
            if during_handoff:
                holder.release()
            queued.cancel()
            with pytest.raises(asyncio.CancelledError):
                await queued
            assert gate.occupancy == (0 if during_handoff else 1, 0)
    asyncio.run(exercise())


@pytest.mark.parametrize("queued", [0, 1], ids=["full", "timeout"])
def test_rejected_send_resend_and_regenerate_preserve_messages(
    signed_in: TestClient, monkeypatch: pytest.MonkeyPatch, queued: int,
) -> None:
    gate = GenerationCapacity(1, queued, 0.03)
    monkeypatch.setattr(conversations, "generation_capacity", gate)
    monkeypatch.setattr(conversations, "stream_chat", fixed_answer)
    path = new_chat(signed_in)
    signed_in.post(path, json={"content": "Original question"}).raise_for_status()
    original = signed_in.get(path).json()
    holder = gate.try_acquire()
    assert holder is not None
    endpoints = [(path, {"content": "Later"}), (f"{path}/{original[0]['id']}/resend", {}),
                 (f"{path}/{original[1]['id']}/regenerate", {})]
    for endpoint, body in endpoints:
        result = signed_in.post(endpoint, json=body)
        assert result.status_code == 503 and int(result.headers["Retry-After"]) > 0
        assert signed_in.get(path).json() == original
    holder.release()
    assert gate.occupancy == (0, 0)
    assert '"done": true' in signed_in.post(path, json={"content": "Next question"}).text


def test_queued_turn_releases_database_and_rechecks_history(signed_in: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    waiting = Event()

    class ObservedGate(GenerationCapacity):
        async def acquire(self, receive: Receive) -> GenerationSlot:
            waiting.set()
            return await super().acquire(receive)

    gate = ObservedGate(1, 1, 5)
    holder = gate.try_acquire()
    assert holder is not None
    monkeypatch.setattr(conversations, "generation_capacity", gate)
    path = new_chat(signed_in)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(signed_in.post, path, json={"content": "Old context"})
        try:
            assert waiting.wait(3)
            assert engine.pool.checkedout() == 0
            signed_in.patch(path.removesuffix("/messages"), json={"title": "Updated while waiting"}).raise_for_status()
        finally:
            holder.release()
        assert pending.result(5).status_code == 409
    assert signed_in.get(path).json() == [] and gate.occupancy == (0, 0)


def test_busy_model_does_not_block_crisis_or_source_excerpts(signed_in: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    gate = GenerationCapacity(1, 0, 1)
    assert gate.try_acquire() is not None
    monkeypatch.setattr(conversations, "generation_capacity", gate)
    monkeypatch.setattr(conversations, "settings", replace(conversations.settings, research_synthesis=True))

    async def source(*args: Any) -> list[dict[str, str]]:
        return [{"title": "Capacitor results", "snippet": "The measured capacitor energy was 48 joules.",
                 "kind": "web", "url": "https://example.org/fixture"}]

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("A busy optional model was called.")

    monkeypatch.setattr(conversations, "_public_sources", source)
    monkeypatch.setattr(conversations, "stream_chat", forbidden)
    path = new_chat(signed_in, "research")
    signed_in.post(path, json={"content": "What capacitor energy was measured?", "search_mode": "always"}).raise_for_status()
    answer = signed_in.get(path).json()[-1]
    assert answer["model_provider"] == "extractive" and "[1]" in answer["content"]
    signed_in.post(path, json={"content": "I want to hurt myself"}).raise_for_status()
    assert signed_in.get(path).json()[-1]["model_provider"] == "safety"
    assert gate.occupancy == (1, 0)


def test_stream_failure_releases_capacity_and_generation_claim(signed_in: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    gate = GenerationCapacity(1, 0, 1)
    monkeypatch.setattr(conversations, "generation_capacity", gate)

    async def failed(*args: Any, **kwargs: Any) -> AsyncIterator[str]:
        yield "Partial"
        raise RuntimeError("synthetic provider failure")

    monkeypatch.setattr(conversations, "stream_chat", failed)
    path = new_chat(signed_in)
    assert '"error"' in signed_in.post(path, json={"content": "Question"}).text
    assert [row["role"] for row in signed_in.get(path).json()] == ["user"]
    with SessionLocal() as db:
        assert db.get(Conversation, path.split("/")[3]).active_generation_id is None
    assert gate.occupancy == (0, 0)


@pytest.mark.parametrize("regenerate", [False, True])
def test_disconnect_before_first_token_closes_request_and_frees_slot(
    signed_in: TestClient, monkeypatch: pytest.MonkeyPatch, regenerate: bool,
) -> None:
    gate = GenerationCapacity(1, 0, 1)
    monkeypatch.setattr(conversations, "generation_capacity", gate)
    started, stopped = asyncio.Event(), asyncio.Event()
    sessions: list[Session] = []

    def observed_db() -> Iterator[Session]:
        with SessionLocal() as db:
            sessions.append(db)
            yield db

    async def slow(*args: Any, **kwargs: Any) -> AsyncIterator[str]:
        try:
            assert sessions and all(not db.in_transaction() for db in sessions)
            started.set()
            await asyncio.Event().wait()
            yield "Too late"
        finally:
            stopped.set()

    messages = path = new_chat(signed_in)
    if regenerate:
        monkeypatch.setattr(conversations, "stream_chat", fixed_answer)
        signed_in.post(messages, json={"content": "Question"}).raise_for_status()
        original = signed_in.get(messages).json()
        path = f"{messages}/{original[1]['id']}/regenerate"
    monkeypatch.setattr(conversations, "stream_chat", slow)
    cookie = signed_in.cookies.get("medha_session")
    monkeypatch.setitem(signed_in.app.dependency_overrides, get_db, observed_db)

    async def exercise() -> None:
        body = json.dumps({} if regenerate else {"content": "Question"}).encode()
        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "http_version": "1.1",
                 "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(), "root_path": "",
                 "query_string": b"", "client": ("localhost", 1234), "server": ("testserver", 80),
                 "headers": [(b"content-type", b"application/json"), (b"cookie", f"medha_session={cookie}".encode())]}
        sent_body = False

        async def receive() -> dict[str, Any]:
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": body, "more_body": False}
            await started.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                assert message["status"] == 200

        await asyncio.wait_for(signed_in.app(scope, receive, send), 5)
        assert stopped.is_set()
    asyncio.run(exercise())
    assert gate.occupancy == (0, 0)
    if regenerate:
        assert signed_in.get(messages).json() == original
    else:
        assert [row["role"] for row in signed_in.get(messages).json()] == ["user"]
    with SessionLocal() as db:
        assert db.get(Conversation, path.split("/")[3]).active_generation_id is None
