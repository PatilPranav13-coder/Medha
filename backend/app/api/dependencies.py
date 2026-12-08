from __future__ import annotations

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.core.security import decode_session_token, session_digest
from app.db import get_db
from app.models import AccountSession, User


def get_current_user(request: Request, db: Session = Depends(get_db)) -> User:
    token = request.cookies.get("medha_session", "")
    user_id = decode_session_token(token)
    session = db.get(AccountSession, session_digest(token)) if user_id else None
    user = db.get(User, user_id) if session and session.user_id == user_id else None
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Sign in to continue.")
    request.state.user_id = user.id
    if getattr(request.state, "limit_chat_user", False):
        # Charge the verified account across all of its sessions and addresses.
        request.app.state.rate_limits["chat_user"].consume(user.id)
    return user
