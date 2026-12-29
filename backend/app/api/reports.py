"""Bounded evidence reports with immutable source snapshots and explicit abstention."""
from __future__ import annotations

import hashlib
import html
import json
from datetime import timezone
from typing import Annotated
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.api.projects import EvidenceRequest, get_owned_project
from app.db import get_db
from app.models import Artifact, Document, User, utc_now
from app.services.retrieval import EvidenceMismatch, search_evidence

router = APIRouter(prefix="/api/projects/{project_id}/research", tags=["research-reports"])
Db = Annotated[Session, Depends(get_db)]
CurrentUser = Annotated[User, Depends(get_current_user)]


class ResearchSearch(EvidenceRequest):
    use_semantic: bool = False


@router.post("/search")
async def search(project_id: str, body: ResearchSearch, db: Db, user: CurrentUser) -> dict:
    get_owned_project(db, project_id, user.id)
    try:
        return await search_evidence(db, user.id, project_id, body.query, use_semantic=body.use_semantic)
    except EvidenceMismatch as exc:
        raise HTTPException(409, "The project evidence changed. Reload the project and retry.") from exc


def report_view(row: Artifact) -> dict:
    timestamp = row.created_at
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return {"id": row.id, "created_at": timestamp.isoformat(), **json.loads(row.content)}


def get_report(db: Session, user_id: str, project_id: str, report_id: str) -> Artifact:
    get_owned_project(db, project_id, user_id)
    row = db.scalar(select(Artifact).where(
        Artifact.id == report_id, Artifact.user_id == user_id, Artifact.project_id == project_id,
        Artifact.kind == "research_report",
    ))
    if row is None:
        raise HTTPException(404, "Report not found.")
    return row


@router.get("/reports")
def list_reports(project_id: str, db: Db, user: CurrentUser) -> list[dict]:
    get_owned_project(db, project_id, user.id)
    rows = db.scalars(select(Artifact).where(
        Artifact.user_id == user.id, Artifact.project_id == project_id, Artifact.kind == "research_report",
    ).order_by(Artifact.created_at.desc(), Artifact.id).limit(100))
    return [{"id": row.id, "name": row.name, "created_at": report_view(row)["created_at"]} for row in rows]


@router.post("/reports", status_code=201)
async def create_report(project_id: str, body: ResearchSearch, db: Db, user: CurrentUser) -> dict:
    result = await search(project_id, body, db, user)
    project = get_owned_project(db, project_id, user.id)
    documents = {doc.id: doc for doc in db.scalars(select(Document).where(
        Document.id.in_([passage["document_id"] for passage in result["passages"]]),
        Document.user_id == user.id, Document.project_id == project_id,
    ))}
    evidence = []
    for index, passage in enumerate(result["passages"], 1):
        document = documents.get(passage["document_id"])
        if document is None:
            raise HTTPException(409, "The project evidence changed. Reload the project and retry.")
        retrieved_at = document.retrieved_at
        if retrieved_at is not None and retrieved_at.tzinfo is None:
            retrieved_at = retrieved_at.replace(tzinfo=timezone.utc)
        passage_sha256 = hashlib.sha256(passage["passage"].encode("utf-8")).hexdigest()
        reader_query = urlencode({
            "project": project_id, "document": document.id, "page": passage["page"] or 1,
            "chunk": passage["chunk"], "sha256": passage_sha256,
        })
        evidence.append({
            **passage, "citation": f"S{index}", "source_sha256": document.sha256,
            "passage_sha256": passage_sha256,
            "source_url": document.source_url, "license_label": document.license_label,
            "retrieved_at": retrieved_at.isoformat() if retrieved_at else None,
            "citation_path": f"/api/projects/{project_id}/research/citations/{document.id}/{passage['chunk']}",
            "reader_path": f"/papers/reader?{reader_query}",
        })
    payload = {
        "title": body.query, "project_name": project.name, "query": body.query,
        "method": "extractive_evidence_report_v1", "retrieval": {key: value for key, value in result.items() if key != "passages"},
        "generated_at": utc_now().isoformat(), "evidence_level": "source_excerpt",
        "status": "evidence_found" if evidence else "insufficient_evidence",
        "summary": (
            f"Located {len(evidence)} source passages for human review. These are source excerpts, not independently verified conclusions."
            if evidence else
            "No matching evidence was found in this project's indexed passages. Nivaru cannot support a conclusion from these sources."
        ),
        "limitations": [
            "This report extracts matching passages; it does not infer causality, assess study quality, or establish scientific truth.",
            "Coverage is limited to uploaded, readable text. Scanned pages, equations, figures, tables and missing documents may require manual review.",
            "Original file hashes and passage snapshots preserve provenance. A licence label is user supplied and does not grant training rights.",
        ],
        "next_steps": [
            "Read the cited passage in its full source context and check its methods, assumptions and limitations.",
            "Record supporting and contradicting evidence; request missing sources before forming a conclusion.",
            "Define a testable hypothesis and a computational experiment with explicit acceptance criteria.",
        ],
        "evidence": evidence, "human_reviewed": False, "training_allowed": False,
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    payload["report_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    row = Artifact(
        user_id=user.id, project_id=project_id, name=body.query[:180], kind="research_report",
        content=json.dumps(payload, ensure_ascii=False),
    )
    db.add(row)
    db.commit()
    return report_view(row)


@router.get("/reports/{report_id}")
def read_report(project_id: str, report_id: str, db: Db, user: CurrentUser) -> dict:
    return report_view(get_report(db, user.id, project_id, report_id))


@router.get("/reports/{report_id}/export")
def export_report(project_id: str, report_id: str, db: Db, user: CurrentUser) -> Response:
    payload = report_view(get_report(db, user.id, project_id, report_id))
    # The export is readable Markdown, but all uploaded material stays quoted data.
    def plain(value: str) -> str:
        return html.escape(value).replace("\r", "").replace("\n", " ")

    parts = [
        "# Nivaru evidence report", "", f"Research question: {plain(payload['query'])}",
        f"Project: {plain(payload['project_name'])}", f"Generated: {payload['generated_at']}",
        f"Status: {payload['status']}", "Evidence level: source excerpt; human review pending", "",
        payload["summary"], "", "## Method", "",
        f"{payload['method']} / {payload['retrieval']['method']}",
        payload["retrieval"]["fallback_reason"] or "", "", "## Evidence snapshots", "",
    ]
    for item in payload["evidence"]:
        location = f"page {item['page']}" if item["page"] else "page unavailable"
        parts.extend([
            f"### [{item['citation']}] {plain(item['filename'])}", "",
            f"Location: {location}, passage {item['chunk']}",
            f"Private citation: {item['citation_path']}",
            f"Original SHA-256: {item['source_sha256'] or 'unavailable for legacy upload'}",
            f"Passage SHA-256: {item['passage_sha256']}",
            f"Source URL (user supplied): {plain(item['source_url']) or 'not recorded'}",
            f"Licence (user supplied): {plain(item['license_label']) or 'not recorded'}", "",
            "\n".join("> " + html.escape(line) for line in item["passage"].splitlines()), "",
        ])
    parts += ["## Limitations", "", *["- " + item for item in payload["limitations"]], "",
              "## Next steps", "", *["- " + item for item in payload["next_steps"]], "",
              f"Report SHA-256: {payload['report_sha256']}",
              "Private citation links require access to this Nivaru project. Source snapshots remain part of this export."]
    return Response("\n".join(parts) + "\n", media_type="text/markdown; charset=utf-8", headers={
        "Content-Disposition": f'attachment; filename="nivaru-report-{report_id}.md"',
        "Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff",
    })
