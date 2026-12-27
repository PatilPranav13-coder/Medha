"""Project research tools: explicit searches and traceable, local evidence comparison."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, contains_eager, load_only

from app.api.dependencies import get_current_user
from app.api.projects import EvidencePassage, EvidenceRequest, get_owned_project
from app.db import get_db
from app.models import Document, DocumentChunk, Project, SavedSearch, User
from app.services.retrieval import EvidenceMismatch, evidence_payload, find_evidence

router = APIRouter(prefix="/api/projects/{project_id}/research", tags=["research"])
Db = Annotated[Session, Depends(get_db)]
CurrentUser = Annotated[User, Depends(get_current_user)]
Identifier = Annotated[str, StringConstraints(min_length=1, max_length=36)]


class SavedSearchView(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    query: str
    created_at: datetime


    @field_validator("created_at")
    @classmethod
    def present_utc(cls, value: datetime) -> datetime:
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


class CompareRequest(EvidenceRequest):
    document_ids: list[Identifier] = Field(min_length=2, max_length=5)

    @field_validator("document_ids")
    @classmethod
    def require_distinct(cls, ids: list[str]) -> list[str]:
        if len(set(ids)) != len(ids):
            raise ValueError("Choose distinct documents.")
        return ids


class ComparisonDocument(BaseModel):
    document_id: str
    filename: str
    passages: list[EvidencePassage]


class Comparison(BaseModel):
    query: str
    documents: list[ComparisonDocument]
    method: str


@router.get("/searches", response_model=list[SavedSearchView])
def list_searches(project_id: str, db: Db, user: CurrentUser) -> list[SavedSearch]:
    get_owned_project(db, project_id, user.id)
    return list(db.scalars(select(SavedSearch).where(SavedSearch.project_id == project_id)
                            .order_by(SavedSearch.created_at.desc(), SavedSearch.id).limit(100)))


@router.post("/searches", response_model=SavedSearchView)
def save_search(project_id: str, body: EvidenceRequest, db: Db, user: CurrentUser) -> SavedSearch:
    get_owned_project(db, project_id, user.id)
    existing = select(SavedSearch).where(SavedSearch.project_id == project_id, SavedSearch.query == body.query)
    row = db.scalar(existing)
    if row is not None:
        return row
    if len(list_searches(project_id, db, user)) >= 100:
        raise HTTPException(409, "Remove a saved search before adding another.")
    row = SavedSearch(project_id=project_id, query=body.query)
    db.add(row)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        concurrent = db.scalar(existing)
        if concurrent is not None:
            return concurrent
        raise HTTPException(409, "Project changed. Reload and try again.") from None
    return row


@router.delete("/searches/{search_id}", status_code=204)
def remove_search(project_id: str, search_id: str, db: Db, user: CurrentUser) -> None:
    get_owned_project(db, project_id, user.id)
    row = db.scalar(select(SavedSearch).where(SavedSearch.project_id == project_id, SavedSearch.id == search_id))
    if row is None:
        raise HTTPException(404, "Saved search not found.")
    db.delete(row)
    db.commit()


@router.post("/compare", response_model=Comparison)
def compare(project_id: str, body: CompareRequest, db: Db, user: CurrentUser) -> Comparison:
    get_owned_project(db, project_id, user.id)
    docs = {doc.id: doc for doc in db.scalars(select(Document).where(
        Document.id.in_(body.document_ids), Document.project_id == project_id, Document.user_id == user.id,
    ))}
    if len(docs) != len(body.document_ids):
        raise HTTPException(404, "One or more documents were not found in this project.")
    try:
        return Comparison(
            query=body.query, method="Local lexical matching; excerpts are not conclusions.",
            documents=[ComparisonDocument(
                document_id=doc_id, filename=docs[doc_id].filename,
                passages=[EvidencePassage.model_validate(item) for item in find_evidence(
                    db, user.id, project_id, body.query, limit=2, document_id=doc_id,
                )],
            ) for doc_id in body.document_ids],
        )
    except EvidenceMismatch as exc:
        raise HTTPException(409, "The project evidence changed. Reload the project and retry.") from exc


@router.get("/citations/{document_id}/{chunk_number}", response_model=EvidencePassage)
def citation(project_id: str, document_id: str, chunk_number: int, db: Db, user: CurrentUser) -> dict:
    get_owned_project(db, project_id, user.id)
    if not 1 <= chunk_number <= 1_000_000:
        raise HTTPException(404, "Passage not found.")
    # A citation identifies a position, which is not unique in the database.
    # Read the filename under the same ownership checks as the passage itself.
    rows = db.scalars(
        select(DocumentChunk)
        .join(DocumentChunk.document)
        .join(Document.project)
        .where(
            Project.user_id == user.id, Document.project_id == project_id, Document.user_id == user.id,
            DocumentChunk.project_id == project_id, DocumentChunk.user_id == user.id,
            DocumentChunk.document_id == document_id, DocumentChunk.chunk_index == chunk_number - 1,
        )
        .options(
            contains_eager(DocumentChunk.document).load_only(Document.filename),
            load_only(DocumentChunk.document_id, DocumentChunk.chunk_index, DocumentChunk.page_number, DocumentChunk.content),
        )
        .limit(2)
    ).all()
    if len(rows) != 1:
        raise HTTPException(404, "Passage not found.")
    return evidence_payload(rows[0])
