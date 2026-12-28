"""The planner can only read a uniquely identified passage from its signed-in preview."""
from __future__ import annotations

import json
from hashlib import sha256

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.db import SessionLocal
from app.factory import engine
from app.intelligence.models import IntelligenceTask
from app.models import Document, DocumentChunk, Project, User

from .test_intelligence_api import BUILD, ROOT, preview, project, submit
from .test_intelligence_api import gateway as gateway
from .test_intelligence_api import offline as offline
from .test_intelligence_context import _memory

ORIGINAL = "Website documentation. Use the private-style-kit. Contrast \u0394 = 3."
CHANGED = "Website documentation. Use the replacement-style-kit."


@pytest.mark.parametrize("change", [
    "unchanged", "text", "duplicate", "filename", "page", "unbound", "different_owner", "different_project",
])
def test_factory_rechecks_the_reviewed_passage(signed_in: TestClient, gateway, change: str) -> None:
    pid = project(signed_in)
    doc = signed_in.post(f"/api/projects/{pid}/documents", files={
        "file": ("guide.txt", ORIGINAL.encode("utf-8")),
    }).raise_for_status().json()
    plan = preview(signed_in, BUILD, project_id=pid)
    assert plan["context"]["document_ids"] == [doc["id"]]
    reference, = [item for item in plan["context"]["items"] if item["origin"] == "document"]
    assert reference["chunk"] == 1
    assert "private-style-kit" not in json.dumps(plan)
    assert "preview_sha256" not in json.dumps(plan)
    assert sha256(ORIGINAL.encode("utf-8")).hexdigest() not in json.dumps(plan)
    result = submit(signed_in, plan, BUILD)

    with SessionLocal.begin() as db:
        entry = db.get(IntelligenceTask, plan["id"])
        chunk = db.scalars(select(DocumentChunk).where(DocumentChunk.document_id == doc["id"])).one()
        assert "private-style-kit" not in json.dumps(entry.context_refs)
        if change == "text":
            chunk.content = CHANGED
        elif change == "duplicate":
            db.add(DocumentChunk(document_id=chunk.document_id, user_id=chunk.user_id, project_id=pid,
                                 chunk_index=chunk.chunk_index, content=CHANGED))
        elif change == "filename":
            db.get(Document, doc["id"]).filename = "replacement-guide.txt"
        elif change == "page":
            chunk.page_number = 2
        elif change == "unbound":
            # Legacy plans have the public reference only. They are still readable.
            entry.context_refs = plan["context"]
        elif change == "different_owner":
            other = User(email="second-owner@example.org", password_hash="unused")
            db.add(other)
            db.flush()
            chunk.user_id = other.id
        elif change == "different_project":
            sibling = Project(name="Other lab", user_id=chunk.user_id)
            db.add(sibling)
            db.flush()
            chunk.project_id = sibling.id

    queued = signed_in.get(ROOT + "/" + plan["id"]).raise_for_status().json()
    assert queued["context"] == plan["context"]
    run_id, fence = engine._claim(SessionLocal, {"plan"}, 30)
    assert run_id == result["run_id"]
    dispatch, = engine._prepare(SessionLocal, run_id, fence)
    payload = json.dumps(dispatch.payload)
    assert "replacement-" not in payload
    assert ("private-style-kit" in payload) == (change == "unchanged")
    assert not gateway.calls
    latest = signed_in.get(ROOT + "/" + plan["id"]).raise_for_status().json()
    assert latest["context"]["stage"] == "selected"
    assert latest["context"]["document_ids"] == ([doc["id"]] if change == "unchanged" else [])
    assert "private-style-kit" not in json.dumps(latest)
    assert "preview_sha256" not in json.dumps(latest)


def test_planner_omits_edited_project_facts_after_review(signed_in: TestClient, gateway) -> None:
    pid = project(signed_in)
    original = _memory(signed_in, "original-library", project_id=pid)
    plan = preview(signed_in, BUILD, project_id=pid)
    assert plan["context"]["memory_ids"] == [original["id"]]
    assert "preview_sha256" not in json.dumps(plan)
    submit(signed_in, plan, BUILD)
    signed_in.patch("/api/memories/" + original["id"], json={
        "kind": "decision", "label": original["label"], "project_id": pid, "content": "unreviewed-library",
    }).raise_for_status()
    with SessionLocal.begin() as db:
        db.get(Project, pid).description = "late-project-change"
    run_id, fence = engine._claim(SessionLocal, {"plan"}, 30)
    dispatch, = engine._prepare(SessionLocal, run_id, fence)
    assert not dispatch.payload.get("private_evidence")
    assert not gateway.calls
    result = signed_in.get(ROOT + "/" + plan["id"]).raise_for_status().json()
    assert result["context"]["items"] == []
    assert result["context"]["stage"] == "selected"
