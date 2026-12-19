"""Paper discovery and metadata-only, owner-scoped project collections."""
from __future__ import annotations

from datetime import datetime
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.agent.service import clean
from app.api.dependencies import get_current_user
from app.api.projects import get_owned_project
from app.core.config import settings
from app.db import get_db
from app.models import SavedPaper, User
from app.services.chat_evidence import private_catalogue_query
from app.services.papers import Paper, PaperSource, SearchResult, discover, paper_key, publication_date, ris_text, safe_https

router = APIRouter(prefix="/api", tags=["papers"])
Db = Annotated[Session, Depends(get_db)]
CurrentUser = Annotated[User, Depends(get_current_user)]


class SearchRequest(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=300)]
    limit: int = Field(default=12, ge=1, le=20)
    pubmed: bool = Field(default=False, strict=True)


class SavedMetadata(Paper):
    # Keep an old entry readable and removable even if its only display link
    # fails today's validation. New saves still require at least one safe link.
    sources: list[PaperSource] = Field(max_length=12)


class SavedPaperView(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    paper: SavedMetadata
    created_at: datetime


@router.post("/papers/search", response_model=SearchResult)
async def search_papers(body: SearchRequest, _user: CurrentUser, db: Db) -> SearchResult:
    if private_catalogue_query(body.query) or clean(db, body.query) != body.query:
        raise HTTPException(422, "Use a public topic without private records or credentials.")
    # Release the authentication transaction before waiting on public services.
    db.close()
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(7.0, connect=3.0), follow_redirects=False, trust_env=False,
        headers={"User-Agent": "MedhaResearch/2.0 (scholarly metadata lookup)"},
    ) as client:
        return await discover(
            client, body.query, body.limit, openalex=settings.openalex_enabled,
            openalex_key=settings.openalex_api_key, semantic_key=settings.semantic_scholar_api_key,
            pubmed=body.pubmed and settings.pubmed_enabled, pubmed_email=settings.pubmed_email,
        )


def _saved(db: Session, project_id: str):
    return select(SavedPaper).where(SavedPaper.project_id == project_id)


def _snapshot(row: SavedPaper) -> SavedPaperView:
    # Older clients could submit arbitrary date strings. Preserve usable
    # records without mutating the owner's original saved metadata on read.
    data = dict(row.paper)
    known = publication_date(data.get("published"))
    if known and data.get("year") and int(known[:4]) != data["year"]:
        data.update(year=None, publication_date_conflict=True)
        known = ""
    data["published"] = known
    refs = data["sources"]
    credited = refs[data.get("abstract_source_index", 0)]
    data["sources"] = [ref for ref in refs if safe_https(ref["url"])]
    if credited not in data["sources"]:
        data.update(abstract="", abstract_source_index=0)
    else:
        data["abstract_source_index"] = data["sources"].index(credited)
    return SavedPaperView(id=row.id, created_at=row.created_at, paper=SavedMetadata.model_validate(data))


@router.get("/projects/{project_id}/papers", response_model=list[SavedPaperView])
def list_papers(project_id: str, db: Db, user: CurrentUser) -> list[SavedPaperView]:
    get_owned_project(db, project_id, user.id)
    rows = db.scalars(_saved(db, project_id).order_by(SavedPaper.created_at.desc(), SavedPaper.id).limit(500))
    return [_snapshot(row) for row in rows]


@router.post("/projects/{project_id}/papers", response_model=SavedPaperView)
def save_paper(project_id: str, paper: Paper, db: Db, user: CurrentUser) -> SavedPaperView:
    get_owned_project(db, project_id, user.id)
    key = paper_key(paper)
    existing = _saved(db, project_id).where(SavedPaper.identity == key)
    saved = db.scalar(existing)
    if saved is not None:
        return _snapshot(saved)
    saved = SavedPaper(project_id=project_id, identity=key, paper=paper.model_dump())
    db.add(saved)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        concurrent = db.scalar(existing)
        if concurrent is not None:
            return _snapshot(concurrent)
        # The project may have been removed since its owner record was checked.
        raise HTTPException(409, "The project collection changed. Reload it and try again.") from None
    return _snapshot(saved)


@router.get("/projects/{project_id}/papers/export")
def export_papers(project_id: str, db: Db, user: CurrentUser) -> Response:
    rows = list_papers(project_id, db, user)
    return Response(
        ris_text([row.paper for row in rows]),
        media_type="application/x-research-info-systems",
        headers={"Content-Disposition": 'attachment; filename="medha-papers.ris"', "Cache-Control": "no-store"},
    )


@router.delete("/projects/{project_id}/papers/{paper_id}", status_code=204)
def remove_paper(project_id: str, paper_id: str, db: Db, user: CurrentUser) -> None:
    get_owned_project(db, project_id, user.id)
    saved = db.scalar(_saved(db, project_id).where(SavedPaper.id == paper_id))
    if saved is None:
        raise HTTPException(404, "Paper not found in this project.")
    db.delete(saved)
    db.commit()
