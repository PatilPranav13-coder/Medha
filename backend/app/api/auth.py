from __future__ import annotations

from secrets import token_urlsafe
from time import time

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy import func, select, text, update
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.core.config import settings
from app.core.security import TOKEN_TTL, create_session_token, hash_password, session_digest, verify_password
from app.db import get_db
from app.models import AccountSession, User, WorkspaceInvitation, utc_now
from app.schemas import UserCreate, UserLogin, UserView

router = APIRouter(prefix="/api/auth", tags=["authentication"])

# Unknown addresses incur the same password verification work as existing accounts.
_DUMMY_PASSWORD_HASH = hash_password(token_urlsafe(32))

NOTICE_VERSION = "workspace-2026-12-04-v1"
NOTICE = (
    "Medha stores your email, password hash and session records to operate your account. "
    "It stores the conversations, project files and memories you choose to add, and sends relevant context "
    "to the model configured by the operator. Enabling web search sends your query to search providers. "
    "If you accept a lab or enterprise invitation, Medha records your membership in that workspace."
)


@router.get("/consent-notice")
def consent_notice() -> dict[str, str]:
    return {"version": NOTICE_VERSION, "notice": NOTICE}


def _set_session(response: Response, user: User, db: Session) -> None:
    token = create_session_token(user.id)
    db.add(AccountSession(token_digest=session_digest(token), user_id=user.id, expires_at=utc_now() + TOKEN_TTL))
    db.commit()
    response.set_cookie(
        "medha_session",
        token,
        max_age=int(TOKEN_TTL.total_seconds()),
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        path="/",
    )


@router.post("/register", response_model=UserView, status_code=status.HTTP_201_CREATED)
def register(body: UserCreate, response: Response, db: Session = Depends(get_db)) -> User:
    if not settings.registration_enabled:
        raise HTTPException(403, "New account registration is disabled on this deployment.")
    if not body.consent or body.consent_version != NOTICE_VERSION:
        raise HTTPException(400, "Review and accept the current signup notice.")
    normalized_email = str(body.email).lower()
    password_hash = hash_password(body.password)
    # Serialize the count and insert across processes. Keep password hashing outside the lock.
    if db.get_bind().dialect.name == "postgresql":
        db.execute(text("LOCK TABLE users IN SHARE ROW EXCLUSIVE MODE"))
    else:
        db.execute(text("BEGIN IMMEDIATE"))
    if db.scalar(select(User.id).where(User.email == normalized_email)):
        raise HTTPException(status_code=409, detail="An account with this email already exists.")
    if db.scalar(select(func.count()).select_from(User)) >= settings.max_users:
        raise HTTPException(503, "Registration capacity has been reached.")
    user = User(email=normalized_email, password_hash=password_hash, consent_version=NOTICE_VERSION, consent_at=utc_now())
    db.add(user)
    try:
        db.flush()
        db.execute(update(WorkspaceInvitation).where(WorkspaceInvitation.email == normalized_email,
                   WorkspaceInvitation.recipient_id.is_(None)).values(recipient_id=user.id))
        _set_session(response, user, db)
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail="An account with this email already exists.") from exc
    return user


@router.post("/login", response_model=UserView)
def login(body: UserLogin, response: Response, db: Session = Depends(get_db)) -> User:
    email = str(body.email).lower()
    denied = HTTPException(status_code=401, detail="Email or password is incorrect.")
    record = db.execute(select(User.id, User.password_hash).where(User.email == email)).one_or_none()
    db.rollback()
    # Release the read transaction before running the expensive password verifier.
    valid = verify_password(body.password, record.password_hash if record else _DUMMY_PASSWORD_HASH)
    if not record:
        raise denied

    # Serialize the decision and session creation. Recheck the credential identity
    # in case the account or its password changed during password verification.
    if db.get_bind().dialect.name == "sqlite":
        db.execute(text("BEGIN IMMEDIATE"))
    user = db.scalar(select(User).where(User.id == record.id).with_for_update())
    if not user or user.password_hash != record.password_hash:
        raise denied
    now = int(time())
    if user.login_locked_until > now:
        raise denied
    if not valid:
        user.failed_login_count = min(11, user.failed_login_count + 1)
        if user.failed_login_count >= 5:
            delay = min(3600, 60 * 2 ** (user.failed_login_count - 5))
            user.login_locked_until = now + delay
        db.commit()
        raise denied
    user.failed_login_count = user.login_locked_until = 0
    _set_session(response, user, db)
    return user


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(request: Request, response: Response, db: Session = Depends(get_db)) -> Response:
    session = db.get(AccountSession, session_digest(request.cookies.get("medha_session", "")))
    if session:
        db.delete(session)
        db.commit()
    response.delete_cookie("medha_session", path="/", httponly=True, secure=settings.cookie_secure, samesite="lax")
    response.status_code = status.HTTP_204_NO_CONTENT
    return response


@router.get("/me", response_model=UserView)
def me(user: User = Depends(get_current_user)) -> User:
    return user
