"""Authenticated reproduction facade; expensive execution remains in workers."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Response
from sqlalchemy import select

from app.agent.models import AgentRun
from app.agent.router import CurrentUser, Db
from app.api.projects import get_owned_project
from app.core.config import settings
from app.reproduction import service
from app.reproduction.schemas import ReproductionCreate

router = APIRouter(prefix="/api/reproductions", tags=["paper reproduction"])

_ERRORS = {
    "csv_required": "Select a retained CSV dataset.",
    "csv_too_large": "This workflow accepts CSV files up to 8 KiB; select a smaller analysis dataset.",
    "csv_encoding": "The dataset must use UTF-8 text encoding.",
    "paper_required": "Select a separate PDF, text or Markdown paper.",
    "quote_mismatch": "Select an exact quotation from the chosen paper passage.",
    "profile_unavailable": "Select an enabled tool-capable profile with configured credentials and sufficient output capacity.",
    "tools_unavailable": "The operator must grant the reproduction workspace, context, evidence and sandbox tools before starting.",
    "sandbox_disabled": "The sandbox worker must be enabled before creating a reproduction.",
    "verification_required": "Complete passing checks on the current source revision are required before publication.",
    "mandatory_checks_missing": "The reproduction's required acceptance checks are missing or changed.",
    "source_changed": "A source no longer matches the frozen reproduction contract.",
    "workspace_evidence_missing": "Complete current workspace receipts are required before publication.",
    "archive_integrity": "The archived output failed its integrity check.",
    "archive_limit": "The output exceeds archive limits or contains credential-like material.",
    "archive_quota": "The Studio or reproduction archive quota is full.",
    "publication_required": "Publish checked results before downloading the complete bundle.",
    "not_terminal": "Wait until the run stops before downloading a partial report.",
    "credential_content_rejected": "Source or request content contains credential-like material. Remove it before continuing.",
}


def _error(exc):
    if str(exc) == "not_found":
        return HTTPException(404, "Reproduction or source not found.")
    return HTTPException(409, _ERRORS.get(str(exc), "The reproduction input or evidence is invalid. Review the selected sources and configuration."))


@router.get("/config")
def config(user: CurrentUser):
    return {"methods": service.METHODS, "limits": {"csv_bytes": service.CSV_BYTES},
            "required_tools": list(service.REQUIRED_TOOLS), "sandbox_enabled": settings.sandbox_enabled}


@router.get("/projects/{project_id}/documents/{document_id}")
def document(project_id: str, document_id: str, db: Db, user: CurrentUser,
             offset: int = Query(0, ge=0, le=100000)):
    try:
        return service.document_details(db, user.id, project_id, document_id, offset)
    except (ValueError, TypeError, UnicodeError) as exc:
        raise _error(exc) from None


@router.post("", status_code=201)
def create(body: ReproductionCreate, db: Db, user: CurrentUser):
    try:
        run = service.create_reproduction(db, user.id, body)
        return service.view(db, run)
    except (ValueError, TypeError, UnicodeError) as exc:
        db.rollback()
        raise _error(exc) from None


@router.get("")
def list_reproductions(db: Db, user: CurrentUser, project_id: str | None = None,
                      limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0, le=100000)):
    if project_id:
        get_owned_project(db, project_id, user.id)
    statement = select(AgentRun).where(AgentRun.user_id == user.id)
    if project_id:
        statement = statement.where(AgentRun.project_id == project_id)
    # JSON lookups compile on both supported dialects. Pagination applies to
    # reproduction runs rather than silently counting unrelated agent runs.
    statement = statement.where(AgentRun.flags["reproduction"]["schema_version"].as_integer() == 1)
    rows = db.scalars(statement.order_by(AgentRun.created_at.desc(), AgentRun.id).offset(offset).limit(limit))
    results = []
    for row in rows:
        try:
            run = service.require_reproduction(db, user.id, row.id)
            results.append(service.view(db, run, include_steps=False))
        except (ValueError, TypeError, UnicodeError):
            continue
    return {"reproductions": results}


@router.get("/{run_id}")
def read(run_id: str, db: Db, user: CurrentUser):
    try:
        return service.view(db, service.require_reproduction(db, user.id, run_id))
    except (ValueError, TypeError, UnicodeError) as exc:
        raise _error(exc) from None


@router.post("/{run_id}/publish")
def publish(run_id: str, db: Db, user: CurrentUser):
    try:
        return service.view(db, service.publish(db, user.id, run_id))
    except (ValueError, TypeError, UnicodeError) as exc:
        db.rollback()
        raise _error(exc) from None


@router.get("/{run_id}/report")
def report(run_id: str, db: Db, user: CurrentUser):
    try:
        run = service.require_reproduction(db, user.id, run_id)
        return Response(service.report(db, run), media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="medha-reproduction-report.md"',
                     "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})
    except (ValueError, TypeError, UnicodeError) as exc:
        raise _error(exc) from None


@router.get("/{run_id}/export")
def export(run_id: str, db: Db, user: CurrentUser):
    try:
        run = service.require_reproduction(db, user.id, run_id)
        return Response(service.export_bundle(db, run), media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="medha-reproduction.zip"',
                     "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})
    except (ValueError, TypeError, UnicodeError) as exc:
        raise _error(exc) from None
