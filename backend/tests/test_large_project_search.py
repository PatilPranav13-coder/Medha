"""Exercise the same late passage through signed-in project search and Research chat."""
from __future__ import annotations

import math

import pytest
from app.api import conversations
from app.db import SessionLocal
from app.models import Document, DocumentChunk
from app.services import retrieval
from fastapi.testclient import TestClient
from sqlalchemy import insert

from . import signup_details

RESULT = "Graphite capacitance measured 48 farads."


@pytest.fixture
def large_project(signed_in: TestClient, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("Local project retrieval attempted a provider call.")

    monkeypatch.setattr(conversations, "_public_sources", forbidden)
    monkeypatch.setattr(conversations, "stream_chat", forbidden)
    monkeypatch.setattr(conversations, "embed_texts", forbidden)
    monkeypatch.setattr(retrieval, "embed_texts", forbidden)
    owner = signed_in.get("/api/auth/me").raise_for_status().json()["id"]
    project = signed_in.post("/api/projects", json={"name": "Notebook"}).raise_for_status().json()["id"]
    sibling = signed_in.post("/api/projects", json={"name": "Other study"}).raise_for_status().json()["id"]
    signed_in.post(
        f"/api/projects/{sibling}/documents", files={"file": ("other.txt", b"Graphite capacitance measured 99 farads.")}
    ).raise_for_status()

    # All passages have five tokens, so BM25 scores reduce to the sum of the matching IDF terms.
    tie = "Graphite calibration log remains unchanged."
    passages = [tie] + ["Routine calibration log remains unchanged."] * 4999 + [tie, RESULT]
    text = "\n".join(passages)
    with SessionLocal() as db:
        document = Document(
            user_id=owner, project_id=project, filename="notebook.txt", extension="txt",
            extracted_text=text, size_bytes=len(text.encode()),
        )
        db.add(document)
        db.flush()
        db.execute(insert(DocumentChunk), [
            {"user_id": owner, "project_id": project, "document_id": document.id, "chunk_index": i, "content": passage}
            for i, passage in enumerate(passages)
        ])
        db.commit()
        return project, document.id


def test_search_ranks_the_whole_project(signed_in: TestClient, large_project: tuple[str, str]) -> None:
    project, document = large_project
    path = f"/api/projects/{project}/research/search"
    query = {"query": "graphite capacitance calibration"}
    response = signed_in.post(path, json=query)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["indexed_passages"] == 5002 and result["method"] == "local_bm25"
    hits = result["passages"]
    assert [hit["document_id"] for hit in hits] == [document] * 8
    assert [hit["chunk"] for hit in hits] == [5002, 1, 5001, 2, 3, 4, 5, 6]
    graphite = math.log(5003 / 3.5)
    capacitance = math.log(5003 / 1.5)
    calibration = math.log(5003 / 5001.5)
    scores = [graphite + capacitance] + [graphite + calibration] * 2 + [calibration] * 5
    assert [hit["score"] for hit in hits] == pytest.approx(scores, abs=1e-8)
    assert hits[0]["passage"] == RESULT
    with TestClient(signed_in.app) as other:
        account = signup_details("outside@example.org", "other-test-password")
        other.post("/api/auth/register", json=account).raise_for_status()
        assert other.post(path, json=query).status_code == 404
        assert other.get(f"/api/projects/{project}/research/citations/{document}/5002").status_code == 404


def test_chat_cites_the_late_measurement(signed_in: TestClient, large_project: tuple[str, str]) -> None:
    project, document = large_project
    body = {"mode": "research", "project_id": project}
    chat = signed_in.post("/api/conversations", json=body).raise_for_status().json()["id"]
    path = f"/api/conversations/{chat}/messages"
    request = {"content": "What capacitance did we record in our lab notebook?", "search_mode": "always"}
    signed_in.post(path, json=request).raise_for_status()
    saved = signed_in.get(path).raise_for_status().json()[-1]
    assert saved["model_provider"] == "extractive" and saved["content"] == RESULT + " [1]"
    source, = saved["sources"]
    assert source["n"] == 1 and source["snippet"] == RESULT
    assert source["url"] == f"/api/projects/{project}/research/citations/{document}/5002"
    assert signed_in.get(source["url"]).raise_for_status().json()["passage"] == RESULT


def test_ranking_sees_the_collection_after_embedding_io(signed_in, monkeypatch):
    """The external wait can outlive the document that permitted it."""
    from dataclasses import replace
    from threading import get_ident

    from sqlalchemy import select

    owner = signed_in.get("/api/auth/me").raise_for_status().json()["id"]
    project = signed_in.post("/api/projects", json={"name": "Updated"}).raise_for_status().json()["id"]
    path = f"/api/projects/{project}"
    document = signed_in.post(path + "/documents", files={
        "file": ("meter.txt", b"Previous observation."),
    }).raise_for_status().json()["id"]
    vector = [1.0] + [0.0] * (retrieval.settings.embedding_dimension - 1)
    with SessionLocal.begin() as db:
        c = db.scalars(select(DocumentChunk).where(DocumentChunk.document_id == document)).one()
        c.embedding_model, c.embedding = "fixture", vector

    event_threads = []
    rank_threads = []
    old_statistics = retrieval._statistics

    def record_thread(*args):
        rank_threads.append(get_ident())
        return old_statistics(*args)

    async def change_during_lookup(queries):
        event_threads.append(get_ident())
        assert queries == ["capacitance"]
        with SessionLocal.begin() as db:
            c = db.scalars(select(DocumentChunk).where(DocumentChunk.document_id == document)).one()
            assert c.user_id == owner
            c.content, c.embedding, c.embedding_model = RESULT, None, None
        return [vector]

    monkeypatch.setattr(retrieval, "settings", replace(retrieval.settings, embedding_model="fixture"))
    monkeypatch.setattr(retrieval, "_statistics", record_thread)
    monkeypatch.setattr(retrieval, "embed_texts", change_during_lookup)
    result = signed_in.post(path + "/research/search", json={
        "query": "capacitance", "use_semantic": True,
    }).raise_for_status().json()
    assert len(event_threads) == len(rank_threads) == 1 and event_threads != rank_threads
    assert result["semantic_passages"] == 0 and result["indexed_passages"] == 1
    assert result["method"] == "local_bm25" and result["fallback_reason"]
    assert [hit["passage"] for hit in result["passages"]] == [RESULT]


def test_cancellation_drains_worker_before_session_reuse(monkeypatch):
    import asyncio
    from threading import Event

    entered, release, finished = Event(), Event(), Event()

    def scan(*args):
        entered.set()
        assert release.wait(5)
        finished.set()
        return {}

    async def scenario():
        with SessionLocal() as db:
            task = asyncio.create_task(retrieval.search_evidence(db, "owner", "project", "term"))
            try:
                assert await asyncio.to_thread(entered.wait, 3)
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert finished.is_set()

    monkeypatch.setattr(retrieval, "_search_project", scan)
    asyncio.run(scenario())
