"""Local-by-default agent retrieval with stored passage identity and provenance.

The existing service owns ranking and optional embedding retrieval. This adapter
adds an authorization boundary and binds every returned quote to its stored row.
Evidence and memories remain untrusted input for the context assembler; project
instructions come from the authenticated owner's explicit project settings.
"""
from __future__ import annotations

import hashlib
from datetime import timezone
from typing import Any

from sqlalchemy import or_, select, tuple_
from sqlalchemy.orm import Session

from app.models import Document, DocumentChunk, Memory, Project
from app.services import retrieval


def _owned_project(db: Session, user_id: str, project_id: str | None) -> Project | None:
    if project_id is None:
        return None
    project = db.scalar(select(Project).where(Project.id == project_id, Project.user_id == user_id)
                        .execution_options(populate_existing=True))
    if project is None:
        raise ValueError("not_found")
    return project


def _query(query: str) -> None:
    if not isinstance(query, str) or len(query) > 12_000:
        raise ValueError("invalid_retrieval_query")


async def retrieve_run_evidence(
    db: Session, user_id: str, project_id: str | None, query: str, *,
    limit: int = 6, use_semantic: bool = False,
) -> dict[str, Any]:
    """Retrieve owned passages without sending text to a provider by default.

    Semantic opt-in sends the query to the configured embedding provider using
    the existing service. No new ranking method or model capability is implied.
    Source hashes refer to the stored original hash; unavailable legacy hashes
    remain null rather than being replaced with a hash of extracted text.
    """
    _query(query)
    if type(limit) is not int or not 1 <= limit <= 32 or type(use_semantic) is not bool:
        raise ValueError("invalid_retrieval_options")
    project = _owned_project(db, user_id, project_id)
    if project is None:
        return {"query": query, "method": "local_bm25", "fallback_reason": None,
                "passages": [], "indexed_passages": 0, "semantic_passages": 0, "embedding_model": None}
    result = await retrieval.search_evidence(db, user_id, project.id, query,
                                             use_semantic=use_semantic, limit=limit)
    # A semantic call may have yielded while documents or their ownership changed.
    _owned_project(db, user_id, project_id)
    references = []
    for hit in result["passages"]:
        if (not isinstance(hit.get("document_id"), str) or type(hit.get("chunk")) is not int
                or hit["chunk"] < 1 or not isinstance(hit.get("passage"), str)):
            raise ValueError("evidence_integrity_error")
        references.append((hit["document_id"], hit["chunk"] - 1))
    if len(set(references)) != len(references) or len(references) > limit:
        raise ValueError("evidence_integrity_error")
    by_reference = {}
    if references:
        statement = select(DocumentChunk, Document).join(Document, Document.id == DocumentChunk.document_id).where(
            DocumentChunk.user_id == user_id, DocumentChunk.project_id == project_id,
            Document.user_id == user_id, Document.project_id == project_id,
            tuple_(DocumentChunk.document_id, DocumentChunk.chunk_index).in_(references),
        ).execution_options(populate_existing=True)
        for chunk, document in db.execute(statement):
            reference = (chunk.document_id, chunk.chunk_index)
            if reference in by_reference:
                # Older databases do not enforce uniqueness of chunk positions.
                raise ValueError("evidence_integrity_error")
            by_reference[reference] = (chunk, document)
    passages = []
    for hit, reference in zip(result["passages"], references):
        rows = by_reference.get(reference)
        if rows is None:
            raise ValueError("evidence_integrity_error")
        chunk, document = rows
        if hit["passage"] != chunk.content or hit.get("page") != chunk.page_number:
            raise ValueError("evidence_integrity_error")
        retrieved_at = document.retrieved_at
        if retrieved_at is not None and retrieved_at.tzinfo is None:
            retrieved_at = retrieved_at.replace(tzinfo=timezone.utc)
        passages.append({
            **hit, "filename": document.filename, "passage_id": chunk.id,
            "source_sha256": document.sha256,
            "passage_sha256": hashlib.sha256(chunk.content.encode("utf-8")).hexdigest(),
            "source_url": document.source_url, "license_label": document.license_label,
            "retrieved_at": retrieved_at.isoformat() if retrieved_at else None,
            "citation_path": f"/api/projects/{project_id}/research/citations/{document.id}/{chunk.chunk_index + 1}",
        })
    return {**result, "passages": passages}


def load_pinned_context(
    db: Session, user_id: str, project_id: str | None, query: str,
) -> dict[str, Any]:
    """Load owned project instructions and ranked project/global memories.

    A general run can use only the owner's global memories. Memories must remain
    labelled untrusted data, including text written earlier by an agent. Project
    instructions are owner-authored settings and may be included with task
    instructions; no agent tool can write them.
    """
    _query(query)
    project = _owned_project(db, user_id, project_id)
    ranked = retrieval.retrieve_memories(db, user_id, project_id, query, limit=4)
    memory_ids = [item.id for item in ranked]
    allowed_scope = Memory.project_id.is_(None)
    if project is not None:
        allowed_scope = or_(allowed_scope, Memory.project_id == project.id)
    rows = list(db.scalars(select(Memory).where(Memory.id.in_(memory_ids), Memory.user_id == user_id, allowed_scope)
                           .execution_options(populate_existing=True))) if memory_ids else []
    by_id = {item.id: item for item in rows}
    if len(by_id) != len(memory_ids):
        raise ValueError("memory_integrity_error")
    return {"instructions": project.instructions if project else "", "memories": [
        {"id": by_id[memory_id].id, "project_id": by_id[memory_id].project_id,
         "label": by_id[memory_id].label, "content": by_id[memory_id].content}
        for memory_id in memory_ids
    ]}
