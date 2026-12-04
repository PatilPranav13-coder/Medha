from __future__ import annotations

import hashlib
from dataclasses import replace

import pytest
from . import signup_details
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.db import SessionLocal
from app.models import Document
from app.services import storage
from tests.test_evidence import sample_pdf


def upload(client: TestClient, name: str = "note.txt", content: bytes = b"Battery capacity was 42 Ah.") -> tuple[str, dict]:
    project = client.post("/api/projects", json={"name": "Storage experiment"}).json()
    path = f"/api/projects/{project['id']}"
    result = client.post(path + "/documents", files={"file": (name, content)}, data={
        "source_url": "https://example.org/lab-note", "license_label": "User-owned research notes",
    })
    assert result.status_code == 201, result.text
    return path, result.json()


def test_original_is_private_hashed_and_safe_to_preview(signed_in: TestClient):
    data = b"<script>fetch('/api/auth/me')</script> Battery capacity was 42 Ah."
    path, doc = upload(signed_in, "../../private.html", data)
    assert doc["filename"] == "private.html"
    assert doc["original_available"] is True and doc["training_allowed"] is False
    assert doc["sha256"] == hashlib.sha256(data).hexdigest()
    assert doc["source_url"] == "https://example.org/lab-note"
    original = signed_in.get(f"{path}/documents/{doc['id']}/original")
    assert original.content == data
    assert original.headers["content-type"].startswith("text/plain")
    assert original.headers["content-security-policy"].startswith("sandbox")
    assert original.headers["x-content-type-options"] == "nosniff"
    assert "no-store" in original.headers["cache-control"]
    preview = signed_in.get(f"{path}/documents/{doc['id']}/preview").json()
    assert preview["text"] == data.decode() and preview["total_pages"] == 1
    assert preview["retrieved_at"]
    with TestClient(signed_in.app) as other:
        assert other.get(f"{path}/documents/{doc['id']}/original").status_code == 401
        other.post("/api/auth/register", json=signup_details("private-original@example.org", "other-test-password"))
        for suffix in ("original", "preview"):
            assert other.get(f"{path}/documents/{doc['id']}/{suffix}").status_code == 404
        assert other.delete(f"{path}/documents/{doc['id']}").status_code == 404
        assert other.patch(f"{path}/documents/{doc['id']}/provenance", json={"source_url": "https://example.org"}).status_code == 404


def test_pdf_page_preview_preserves_blank_pages(signed_in: TestClient):
    path, doc = upload(signed_in, "lab.pdf", sample_pdf())
    endpoint = f"{path}/documents/{doc['id']}/preview"
    first = signed_in.get(endpoint).json()
    assert first["total_pages"] == 3
    assert signed_in.get(endpoint + "?page=2").json()["text"] == ""
    assert "47 ohms" in signed_in.get(endpoint + "?page=3").json()["text"]
    assert signed_in.get(endpoint + "?page=4").status_code == 404
    assert signed_in.get(endpoint + "?page=0").status_code == 422


def test_legacy_pdf_citations_reopen_known_pages_without_claiming_an_original(signed_in: TestClient):
    path, doc = upload(signed_in, "legacy.pdf", sample_pdf())
    with SessionLocal() as db:
        document = db.get(Document, doc["id"])
        storage.delete_original(document.storage_key)
        document.storage_key = None
        document.sha256 = None
        db.commit()
    preview = signed_in.get(f"{path}/documents/{doc['id']}/preview?page=3")
    assert preview.status_code == 200
    payload = preview.json()
    assert payload["page"] == 3 and "47 ohms" in payload["text"]
    assert payload["preview_method"] == "stored_page_passages"
    assert payload["page_count_exact"] is False
    assert payload["document"]["original_available"] is False
    assert signed_in.get(f"{path}/documents/{doc['id']}/original").status_code == 404


def test_original_integrity_and_cleanup(signed_in: TestClient):
    path, doc = upload(signed_in)
    with SessionLocal() as db:
        document = db.scalar(select(Document).where(Document.id == doc["id"]))
        key = document.storage_key
    stored = storage.storage_root() / key
    stored.write_bytes(b"tampered")
    assert signed_in.get(f"{path}/documents/{doc['id']}/original").status_code == 409
    assert signed_in.delete(f"{path}/documents/{doc['id']}").status_code == 204
    assert not stored.exists()
    path2, doc2 = upload(signed_in)
    with SessionLocal() as db:
        key2 = db.get(Document, doc2["id"]).storage_key
    assert signed_in.delete(path2).status_code == 204
    assert not (storage.storage_root() / key2).exists()


def test_storage_rejects_traversal_and_oversize(monkeypatch):
    with pytest.raises(ValueError):
        storage.read_original("../../secret.txt", None)
    monkeypatch.setattr(storage, "settings", replace(storage.settings, max_upload_bytes=3))
    with pytest.raises(ValueError):
        storage.save_original(b"four")


def test_storage_rejects_symlinks(tmp_path):
    outside = tmp_path / "secret"
    outside.write_text("outside")
    key = "a" * 32 + ".bin"
    try:
        (storage.storage_root() / key).symlink_to(outside)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows did not grant this process permission to create the symlink fixture")
        raise
    with pytest.raises(ValueError):
        storage.read_original(key, hashlib.sha256(b"outside").hexdigest())
    storage.delete_original(key)
    assert outside.read_text() == "outside"


def test_metadata_rejects_active_url_schemes_and_preserves_hash(signed_in: TestClient):
    path, doc = upload(signed_in)
    endpoint = f"{path}/documents/{doc['id']}/provenance"
    for value in ("javascript:alert(1)", "file:///etc/passwd", "https://user:password@example.org/a", "https://example.org/\nheader"):
        assert signed_in.patch(endpoint, json={"source_url": value}).status_code == 422
    updated = signed_in.patch(endpoint, json={"source_url": "https://example.org/new", "license_label": "CC BY 4.0"}).json()
    assert updated["sha256"] == doc["sha256"] and updated["training_allowed"] is False


def test_failed_indexing_does_not_leave_orphaned_original(signed_in: TestClient, monkeypatch):
    from app.api import projects

    async def failed_index(*args, **kwargs):
        raise ValueError("fixture indexing failure")

    monkeypatch.setattr(projects, "index_document", failed_index)
    with pytest.raises(ValueError, match="fixture indexing failure"):
        upload(signed_in)
    assert list(storage.storage_root().iterdir()) == []
    with SessionLocal() as db:
        assert list(db.scalars(select(Document))) == []


def test_upload_requires_explicit_opt_in_before_sending_text_to_embedding_provider(signed_in: TestClient, monkeypatch):
    from app.models import DocumentChunk
    from app.services import retrieval

    calls = []

    async def embed(texts):
        calls.append(texts)
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(retrieval, "embed_texts", embed)
    monkeypatch.setattr(retrieval, "settings", replace(retrieval.settings, embedding_model="fixture-index"))
    path, doc = upload(signed_in)
    assert calls == []
    with SessionLocal() as db:
        chunk = db.scalar(select(DocumentChunk).where(DocumentChunk.document_id == doc["id"]))
        assert chunk.embedding is None and chunk.embedding_model is None
    response = signed_in.post(path + "/documents", files={"file": ("semantic.txt", b"Opted in source text.")}, data={"use_semantic": "true"})
    assert response.status_code == 201
    assert calls == [["Opted in source text."]]
    with SessionLocal() as db:
        chunk = db.scalar(select(DocumentChunk).where(DocumentChunk.document_id == response.json()["id"]))
        assert chunk.embedding == [1.0, 0.0] and chunk.embedding_model == "fixture-index"
