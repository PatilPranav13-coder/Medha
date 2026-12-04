"""Owner-managed organization seats. A membership never grants access to personal projects."""
from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import delete, func, or_, select, text, update
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.core.config import settings
from app.core.security import session_digest
from app.db import get_db
from app.models import User, Workspace, WorkspaceInvitation, WorkspaceMember, utc_now

router = APIRouter(prefix="/api/workspaces", tags=["workspaces"])


class Recipient(BaseModel):
    email: EmailStr


class JoinInvitation(BaseModel):
    token: str = Field(min_length=1, max_length=128)


def _csrf(request: Request) -> str:
    session = request.cookies.get("medha_session", "")
    return hmac.new(settings.auth_secret.encode(), b"workspace-csrf\0" + session.encode(), hashlib.sha256).hexdigest()


def _writer(request: Request, user: User = Depends(get_current_user)) -> User:
    supplied = request.headers.get("X-CSRF-Token", "").encode()
    if not hmac.compare_digest(supplied, _csrf(request).encode()):
        raise HTTPException(403, "Refresh the workspace page and try again.")
    return user


@router.get("")
def memberships(request: Request, db: Session = Depends(get_db), user: User = Depends(get_current_user)) -> dict:
    rows = db.execute(select(Workspace.id, Workspace.name, Workspace.kind, WorkspaceMember.role)
                      .join(WorkspaceMember).where(WorkspaceMember.user_id == user.id)
                      .order_by(Workspace.name, Workspace.id)).mappings()
    return {"workspaces": [dict(row) for row in rows], "csrf_token": _csrf(request)}


def provision(db: Session, kind: str, name: str, owner_email: str, seats: int) -> Workspace:
    minimum = {"laboratory": 10, "enterprise": 5}.get(kind)
    if minimum is None or seats < minimum or not 1 <= len(name.strip()) <= 120:
        raise ValueError("Choose a workspace name and at least 10 laboratory or 5 enterprise seats.")
    owner = db.scalar(select(User).where(User.email == owner_email.strip().lower()))
    if owner is None:
        raise ValueError("The workspace owner needs a personal account first.")
    workspace = Workspace(kind=kind, name=name.strip(), seat_limit=seats)
    db.add(workspace)
    db.flush()
    db.add(WorkspaceMember(workspace_id=workspace.id, user_id=owner.id, role="owner"))
    db.commit()
    return workspace


def _lock_owned(db: Session, workspace_id: str, owner_id: str) -> int:
    owned = select(WorkspaceMember.workspace_id).where(WorkspaceMember.user_id == owner_id, WorkspaceMember.role == "owner")
    # A no-op UPDATE acquires the row lock on PostgreSQL and the writer lock on SQLite.
    # All changes to reserved and occupied seats take this same lock through commit.
    limit = db.scalar(update(Workspace).where(Workspace.id == workspace_id, Workspace.id.in_(owned))
                      .values(seat_limit=Workspace.seat_limit).returning(Workspace.seat_limit))
    if limit is None:
        raise HTTPException(403, "Workspace owner access required.")
    return limit


@router.post("/{workspace_id}/invitations", status_code=201)
def invite(workspace_id: str, body: Recipient, db: Session = Depends(get_db), user: User = Depends(_writer)) -> dict:
    email = str(body.email).lower()
    # Serialize with registration so an invitation issued during signup always binds to that account.
    if db.get_bind().dialect.name == "postgresql":
        db.execute(text("LOCK TABLE users IN SHARE MODE"))
    seats = _lock_owned(db, workspace_id, user.id)
    recipient_id = db.scalar(select(User.id).where(User.email == email))
    if recipient_id and db.get(WorkspaceMember, (workspace_id, recipient_id)):
        raise HTTPException(409, "That person already belongs to the workspace.")
    now = utc_now()
    db.execute(delete(WorkspaceInvitation).where(WorkspaceInvitation.workspace_id == workspace_id,
               or_(WorkspaceInvitation.expires_at <= now, WorkspaceInvitation.email == email)))
    occupied = db.scalar(select(func.count()).select_from(WorkspaceMember).where(WorkspaceMember.workspace_id == workspace_id))
    reserved = db.scalar(select(func.count()).select_from(WorkspaceInvitation).where(WorkspaceInvitation.workspace_id == workspace_id))
    if occupied + reserved >= seats:
        raise HTTPException(409, "All workspace seats are occupied or reserved.")
    token = secrets.token_urlsafe(32)
    db.add(WorkspaceInvitation(token_hash=session_digest(token), email=email, recipient_id=recipient_id,
                              issued_by=user.id, workspace_id=workspace_id, expires_at=now + timedelta(days=7)))
    db.commit()
    return {"token": token}


@router.delete("/{workspace_id}/invitations")
def revoke(workspace_id: str, body: Recipient, db: Session = Depends(get_db), user: User = Depends(_writer)) -> dict:
    _lock_owned(db, workspace_id, user.id)
    db.execute(delete(WorkspaceInvitation).where(WorkspaceInvitation.workspace_id == workspace_id,
                                                 WorkspaceInvitation.email == str(body.email).lower()))
    db.commit()
    return {"revoked": True}


@router.post("/join")
def join(body: JoinInvitation, db: Session = Depends(get_db), user: User = Depends(_writer)) -> dict:
    match = (WorkspaceInvitation.token_hash == session_digest(body.token), WorkspaceInvitation.email == user.email,
             WorkspaceInvitation.recipient_id == user.id)
    target = select(WorkspaceInvitation.workspace_id).where(*match).scalar_subquery()
    workspace_id = db.scalar(update(Workspace).where(Workspace.id == target)
                             .values(seat_limit=Workspace.seat_limit).returning(Workspace.id))
    # Recheck under the lock. A revoke, expiry or prior redemption may have won the race.
    if workspace_id is None or not db.scalar(delete(WorkspaceInvitation).where(
        *match, WorkspaceInvitation.expires_at > utc_now()).returning(WorkspaceInvitation.workspace_id)):
        raise HTTPException(400, "This invitation is invalid or unavailable for your account.")
    db.add(WorkspaceMember(workspace_id=workspace_id, user_id=user.id, role="member"))
    db.commit()
    return {"id": workspace_id, "role": "member"}
