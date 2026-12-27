from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from urllib.parse import parse_qs, urlsplit

from fastapi.testclient import TestClient
from . import signup_details
from sqlalchemy import select

from app.db import SessionLocal
from app.models import DocumentChunk
from app.services import retrieval


def source(client: TestClient, path: str, name: str, text: str) -> dict:
    response = client.post(path + "/documents", files={"file": (name, text.encode())})
    assert response.status_code == 201
    return response.json()


def test_report_keeps_verifiable_snapshots_and_abstains(signed_in: TestClient):
    project = signed_in.post("/api/projects", json={"name": "Battery study"}).json()["id"]
    path = f"/api/projects/{project}"
    text = "Battery capacity was 42 Ah, measured at 20 degrees C."
    doc = source(signed_in, path, "measurement.txt", text)
    response = signed_in.post(path + "/research/reports", json={"query": "battery capacity"})
    assert response.status_code == 201
    report = response.json()
    assert report["status"] == "evidence_found" and report["human_reviewed"] is False
    assert report["method"] == "extractive_evidence_report_v1"
    evidence = report["evidence"][0]
    assert evidence["passage"] == text
    assert evidence["source_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert evidence["passage_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert signed_in.get(evidence["citation_path"]).json()["passage"] == text
    original_payload = {key: value for key, value in report.items() if key not in {"id", "created_at", "report_sha256"}}
    assert hashlib.sha256(json.dumps(original_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == report["report_sha256"]
    endpoint = path + "/research/reports/" + report["id"]
    assert signed_in.get(endpoint).json() == report
    export = signed_in.get(endpoint + "/export")
    assert export.status_code == 200 and text in export.text
    assert evidence["passage_sha256"] in export.text
    assert signed_in.get(path + "/research/reports").json()[0]["id"] == report["id"]
    missing = signed_in.post(path + "/research/reports", json={"query": "photovoltaic efficiency"}).json()
    assert missing["status"] == "insufficient_evidence" and missing["evidence"] == []
    assert "cannot support a conclusion" in missing["summary"]
    signed_in.delete(f"{path}/documents/{doc['id']}")
    assert signed_in.get(endpoint).json()["evidence"] == report["evidence"]

    with TestClient(signed_in.app) as other:
        other.post("/api/auth/register", json=signup_details("private-report@example.org", "other-test-password"))
        for suffix in ("", "/export"):
            assert other.get(endpoint + suffix).status_code == 404
        assert other.post(path + "/research/reports", json={"query": "battery"}).status_code == 404
        assert other.get(path + "/research/reports").status_code == 404
        assert other.post(path + "/research/search", json={"query": "battery"}).status_code == 404


def test_report_reader_identifies_passage_beyond_preview(signed_in: TestClient):
    project = signed_in.post("/api/projects", json={"name": "Long document"}).json()["id"]
    path = f"/api/projects/{project}"
    finding = "Battery capacity was 42 Ah."
    doc = source(signed_in, path, "measurement.txt", "Context. " * 4550 + finding)
    preview = signed_in.get(f"{path}/documents/{doc['id']}/preview").json()
    assert preview["truncated"] and finding not in preview["text"]

    response = signed_in.post(path + "/research/reports", json={"query": "battery capacity"})
    assert response.status_code == 201
    item, = response.json()["evidence"]
    cited = signed_in.get(item["citation_path"]).json()
    assert cited["chunk"] > 1 and finding in cited["passage"]
    assert cited["passage"] == item["passage"]
    reader = urlsplit(item["reader_path"])
    assert reader.path == "/papers/reader"
    assert parse_qs(reader.query) == {
        "project": [project],
        "document": [doc["id"]],
        "page": ["1"],
        "chunk": [str(cited["chunk"])],
        "sha256": [hashlib.sha256(cited["passage"].encode()).hexdigest()],
    }


def test_hybrid_fuses_both_signals_and_never_searches_other_projects(signed_in: TestClient, monkeypatch):
    project = signed_in.post("/api/projects", json={"name": "Hybrid retrieval"}).json()["id"]
    path = f"/api/projects/{project}"
    a = source(signed_in, path, "keywords.txt", "Battery current.")
    b = source(signed_in, path, "both.txt", "Battery cell.")
    c = source(signed_in, path, "related.txt", "Electrochemical energy.")
    with SessionLocal() as db:
        for chunk in db.scalars(select(DocumentChunk)):
            chunk.embedding = [0.0, 1.0] if chunk.document_id == a["id"] else [1.0, 0.0]
            chunk.embedding_model = "fixture-embedding"
        db.commit()
    monkeypatch.setattr(retrieval, "settings", replace(retrieval.settings, embedding_model="fixture-embedding"))
    calls = []

    async def embeddings(texts):
        from app.db import engine
        assert engine.pool.checkedout() == 0
        calls.append(texts)
        return [[1.0, 0.0]]

    monkeypatch.setattr(retrieval, "embed_texts", embeddings)
    lexical = signed_in.post(path + "/research/search", json={"query": "battery"}).json()
    assert calls == [] and lexical["method"] == "local_bm25"
    assert {row["document_id"] for row in lexical["passages"]} == {a["id"], b["id"]}
    hybrid = signed_in.post(path + "/research/search", json={"query": "battery", "use_semantic": True}).json()
    assert calls == [["battery"]] and hybrid["method"] == "hybrid_bm25_cosine_rrf"
    assert hybrid["passages"][0]["document_id"] == b["id"]
    assert {row["document_id"] for row in hybrid["passages"]} == {a["id"], b["id"], c["id"]}
    outside = signed_in.post("/api/projects", json={"name": "Separate project"}).json()["id"]
    other = signed_in.post(f"/api/projects/{outside}/research/search", json={"query": "battery", "use_semantic": True}).json()
    assert other["passages"] == []


def test_missing_or_changed_embeddings_fall_back_without_unrelated_results(signed_in: TestClient, monkeypatch):
    project = signed_in.post("/api/projects", json={"name": "Lexical fallback"}).json()["id"]
    path = f"/api/projects/{project}"
    doc = source(signed_in, path, "material.txt", "The elastic modulus is 70 GPa.")
    with SessionLocal() as db:
        row = db.scalar(select(DocumentChunk).where(DocumentChunk.document_id == doc["id"]))
        row.embedding = [1.0, 0.0]
        row.embedding_model = "old-model"
        db.commit()
    monkeypatch.setattr(retrieval, "settings", replace(retrieval.settings, embedding_model="new-model"))

    async def forbidden_network(_texts):
        raise AssertionError("No provider request is needed when all indexed vectors are stale.")

    monkeypatch.setattr(retrieval, "embed_texts", forbidden_network)
    result = signed_in.post(path + "/research/search", json={"query": "modulus", "use_semantic": True}).json()
    assert result["method"] == "local_bm25" and result["fallback_reason"]
    assert len(result["passages"]) == 1
    assert signed_in.post(path + "/research/search", json={"query": "quantum entanglement"}).json()["passages"] == []


def test_general_chat_memory_cannot_include_an_unrelated_projects_context(signed_in: TestClient):
    user_id = signed_in.get("/api/auth/me").json()["id"]
    project_id = signed_in.post("/api/projects", json={"name": "Confidential experiment"}).json()["id"]
    other_id = signed_in.post("/api/projects", json={"name": "Separate experiment"}).json()["id"]
    global_memory = signed_in.post("/api/memories", json={
        "label": "Personal preference", "content": "Use SI units.",
    }).json()["id"]
    project_memory = signed_in.post("/api/memories", json={
        "label": "Private formula", "content": "Secret catalyst recipe.", "project_id": project_id,
    }).json()["id"]
    signed_in.post("/api/memories", json={
        "label": "Other formula", "content": "Secret experimental composition.", "project_id": other_id,
    })
    with SessionLocal() as db:
        general = retrieval.retrieve_memories(db, user_id, None, "secret formula")
        assert [item.id for item in general] == [global_memory]
        scoped = retrieval.retrieve_memories(db, user_id, project_id, "secret formula")
        assert {item.id for item in scoped} == {global_memory, project_memory}
