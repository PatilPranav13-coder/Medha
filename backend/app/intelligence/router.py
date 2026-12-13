"""Authenticated, bounded, owner-only request intake."""
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.db import get_db
from app.intelligence import orchestrator
from app.intelligence.contracts import Confirmation, Intake, Receipt
from app.intelligence.observation import observe, owned
from app.models import User

router = APIRouter(prefix="/api/intelligence/tasks", tags=["intelligence"])
Db = Annotated[Session, Depends(get_db)]
Owner = Annotated[User, Depends(get_current_user)]


@router.post("", status_code=201)
async def preview(body: Intake, db: Db, user: Owner) -> Receipt:
    return await orchestrator.preview(db, user, body)


@router.get("/{task_id}")
def read(task_id: str, db: Db, user: Owner) -> Receipt:
    return observe(db, owned(db, task_id, user.id))


@router.post("/{task_id}/dispatch")
async def dispatch(task_id: str, body: Confirmation, request: Request, db: Db, user: Owner) -> Receipt:
    return await orchestrator.dispatch(db, user, task_id, body.prompt, request)


@router.post("/{task_id}/cancel")
def cancel(task_id: str, db: Db, user: Owner) -> Receipt:
    return orchestrator.cancel(db, user, task_id)
