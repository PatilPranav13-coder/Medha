"""Inspectable platform capabilities and user-owned activity metadata."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.api.dependencies import get_current_user
from app.core.config import settings
from app.db import get_db
from app.models import AuditEvent, User
from app.services.ai import model_catalog
from app.gateway.profiles import profile_view, profiles_for

router = APIRouter(prefix="/api", tags=["platform"])


@router.get("/capabilities")
def capabilities(user: User = Depends(get_current_user)):
    return {
        "version": "0.2.0",
        "application": "backend/app",
        "model": model_catalog(),
        "capabilities": [
            {"name": "Research workspace", "status": "implemented", "detail": "Accounts, private projects, conversations, memories and scholarly collections."},
            {"name": "Research reports", "status": "implemented", "detail": "Extractive reports with stored source passages and original-file hashes; no automated scientific validation."},
            {"name": "Computational notebook", "status": "implemented", "detail": "Human-approved, bounded deterministic tools with input/result provenance and replay."},
            {"name": "Native model inference", "status": "configured" if settings.ai_provider == "native" and model_catalog()["configured"] else "requires_checkpoint", "detail": "A compatible native checkpoint and PyTorch runtime are required; loading does not prove model quality."},
            {"name": "Nivaru 1B", "status": "training_pipeline", "detail": "Native architecture, tokenizer, reproducible preparation and checkpoint resume. Meaningful training and held-out evaluation remain."},
            {"name": "Nivaru 1T", "status": "architecture_specification", "detail": "Parameter and resource estimates; no distributed training run or trained checkpoint."},
            {"name": "Scientific solvers and laboratories", "status": "planned", "detail": "CFD, EDA, robotics, physical instruments and certified designs require separate integrations and validation."},
        ],
    }


@router.post("/models/verify")
async def verify_model(user: User = Depends(get_current_user), db: Session = Depends(get_db),
                       profile_id: str | None = Query(default=None, min_length=1, max_length=80)):
    if profile_id is not None:
        profile = next((row for row in profiles_for(db, user.id) if row.id == profile_id), None) if settings.agent_enabled else None
        if profile is None:
            raise HTTPException(404, "Model profile not found.")
        return {**profile_view(profile), "check": "local_configuration", "capability_evaluated": False,
                "notice": "Local configuration only. Run the owner smoke command for a live provider check."}
    if settings.ai_provider != "native":
        raise HTTPException(409, "This check loads native Nivaru checkpoints. Select the native provider first.")
    from app.services.native_model import verify_native
    try:
        return await run_in_threadpool(verify_native)
    except ValueError as exc:
        raise HTTPException(503, str(exc)) from exc


@router.get("/activity")
def activity(limit: int = Query(50, ge=1, le=100), db: Session = Depends(get_db),
             user: User = Depends(get_current_user)):
    rows = db.scalars(select(AuditEvent).where(AuditEvent.user_id == user.id)
                      .order_by(AuditEvent.created_at.desc()).limit(limit))
    return [{"id": row.id, "action": row.action, "resource_type": row.resource_type,
             "resource_id": row.resource_id, "status_code": row.status_code,
             "request_id": row.request_id, "created_at": row.created_at} for row in rows]
