"""Private agent run controls and reconnectable, bounded event streams.

Request/stream limits are process-local safeguards for the initial deployment.
Run spending and worker claims are enforced separately through the database.
"""
from __future__ import annotations

import asyncio
import json
import re
import secrets
import time
from collections import deque
from datetime import datetime, timezone
from threading import Lock
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session
from starlette.background import BackgroundTask

from app.api.dependencies import get_current_user
from app.core.config import settings
from app.core.security import decode_session_token, session_digest
from app.db import SessionLocal, get_db
from app.gateway.security import redact_data
from app.models import AccountSession, User
from app.agent.models import AgentEvent, AgentRun
from app.agent.schemas import ApprovalRequest, RunCreate
from app.agent.service import approve_run, clean, control_run, create_run, owned_run, public_data, run_view

router = APIRouter(prefix="/api/agent/runs", tags=["agent runs"])
Db = Annotated[Session, Depends(get_db)]

RATE_WINDOW_SECONDS = 60.0
RATE_LIMITS = {"read": 120, "write": 30, "control": 30, "events": 10}
MAX_RATE_BUCKETS = 10_000
MAX_STREAMS_PER_OWNER = 2
STREAM_MAX_SECONDS = 30.0
STREAM_POLL_SECONDS = 0.25
STREAM_BATCH_SIZE = 100
MAX_EVENT_ID = 2**63 - 1
_rate_lock = Lock()
_rate_windows: dict[tuple[str, str], deque[float]] = {}
_active_streams: dict[str, dict[str, float]] = {}

_EVENT_KINDS = frozenset({
    "step_started", "step_finished", "text_delta", "tool_call", "approval_required",
    "verification", "budget", "done", "error",
})
_TERMINAL_OR_IDLE = frozenset({
    "succeeded", "failed", "cancelled", "budget_exhausted", "waiting_approval", "paused",
})


def _limit(user_id: str, scope: str) -> None:
    now = time.monotonic()
    key = (user_id, scope)
    with _rate_lock:
        if key not in _rate_windows and len(_rate_windows) >= MAX_RATE_BUCKETS:
            for old_key, values in list(_rate_windows.items()):
                if not values or now - values[-1] >= RATE_WINDOW_SECONDS:
                    del _rate_windows[old_key]
            if len(_rate_windows) >= MAX_RATE_BUCKETS:
                raise HTTPException(429, "Agent request capacity reached. Try again shortly.",
                                    headers={"Retry-After": "60"})
        window = _rate_windows.setdefault(key, deque())
        while window and now - window[0] >= RATE_WINDOW_SECONDS:
            window.popleft()
        if len(window) >= RATE_LIMITS[scope]:
            raise HTTPException(429, "Too many agent requests. Try again shortly.",
                                headers={"Retry-After": "60"})
        window.append(now)


def _access(request: Request, user: Annotated[User, Depends(get_current_user)]) -> User:
    # Authentication runs before the flag check; no new anonymous surface exists.
    if not settings.agent_enabled:
        raise HTTPException(404, "Agent runs are not enabled.")
    if request.url.path.endswith("/events"):
        scope = "events"
    elif request.url.path.endswith(("/cancel", "/pause", "/resume")):
        scope = "control"
    else:
        scope = "read" if request.method == "GET" else "write"
    _limit(user.id, scope)
    return user


CurrentUser = Annotated[User, Depends(_access)]


def _conflict(issue: ValueError) -> HTTPException:
    if str(issue) == "not_found":
        return HTTPException(404, "Agent run not found.")
    # Service codes are intentionally not echoed: future exceptions might carry
    # model/tool content. The current record gives the owner reviewable context.
    return HTTPException(409, "The run cannot accept this action. Reload its current state and approval proposal.")


def _view(db: Session, run: AgentRun, *, include_steps: bool = True) -> dict:
    return clean(db, public_data(run_view(db, run, include_steps=include_steps)))


@router.post("", status_code=201)
def create(body: RunCreate, db: Db, user: CurrentUser) -> dict:
    try:
        run = create_run(db, user.id, body)
    except ValueError as issue:
        raise _conflict(issue) from None
    return _view(db, run)


@router.get("")
def list_runs(db: Db, user: CurrentUser,
              limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0, le=1_000_000)) -> dict:
    rows = db.scalars(select(AgentRun).where(AgentRun.user_id == user.id)
                      .order_by(AgentRun.created_at.desc(), AgentRun.id)
                      .offset(offset).limit(limit))
    return {"runs": [_view(db, row, include_steps=False) for row in rows]}


@router.get("/{run_id}")
def read(run_id: str, db: Db, user: CurrentUser) -> dict:
    try:
        return _view(db, owned_run(db, user.id, run_id))
    except ValueError as issue:
        raise _conflict(issue) from None


def _control(db: Session, user_id: str, run_id: str, action: str) -> dict:
    try:
        return _view(db, control_run(db, user_id, run_id, action))
    except ValueError as issue:
        raise _conflict(issue) from None


@router.post("/{run_id}/cancel")
def cancel(run_id: str, db: Db, user: CurrentUser) -> dict:
    return _control(db, user.id, run_id, "cancel")


@router.post("/{run_id}/pause")
def pause(run_id: str, db: Db, user: CurrentUser) -> dict:
    return _control(db, user.id, run_id, "pause")


@router.post("/{run_id}/resume")
def resume(run_id: str, db: Db, user: CurrentUser) -> dict:
    return _control(db, user.id, run_id, "resume")


@router.post("/{run_id}/approve")
def approve(run_id: str, body: ApprovalRequest, db: Db, user: CurrentUser) -> dict:
    try:
        return _view(db, approve_run(db, user.id, run_id, body))
    except ValueError as issue:
        raise _conflict(issue) from None


def _take_stream(user_id: str) -> str:
    now = time.monotonic()
    with _rate_lock:
        for owner, streams in list(_active_streams.items()):
            for key, deadline in list(streams.items()):
                if deadline <= now:
                    del streams[key]
            if not streams:
                del _active_streams[owner]
        streams = _active_streams.setdefault(user_id, {})
        if len(streams) >= MAX_STREAMS_PER_OWNER:
            raise HTTPException(429, "Close another agent event stream before opening this one.",
                                headers={"Retry-After": "30"})
        key = secrets.token_hex(16)
        # Expiry also cleans up requests disconnected before their generator starts.
        streams[key] = now + STREAM_MAX_SECONDS + 5
        return key


def _release_stream(user_id: str, key: str) -> None:
    with _rate_lock:
        streams = _active_streams.get(user_id)
        if streams is not None:
            streams.pop(key, None)
            if not streams:
                del _active_streams[user_id]


def _session_valid(db: Session, token: str, digest: str, user_id: str) -> bool:
    if decode_session_token(token) != user_id:
        return False
    session = db.get(AccountSession, digest)
    if session is None or session.user_id != user_id:
        return False
    expires = session.expires_at
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    return expires > datetime.now(timezone.utc)


def _frame(kind: str, payload: dict, *, event_id: int | None = None) -> str:
    prefix = f"id: {event_id}\n" if event_id is not None else ""
    encoded = json.dumps(redact_data(public_data(payload)), ensure_ascii=False,
                         allow_nan=False, separators=(",", ":"))
    return f"{prefix}event: {kind}\ndata: {encoded}\n\n"


@router.get("/{run_id}/events")
async def events(run_id: str, request: Request, db: Db, user: CurrentUser,
                 after: int = Query(0, ge=0, le=MAX_EVENT_ID),
                 last_event_id: Annotated[str | None, Header(alias="Last-Event-ID", max_length=19)] = None):
    owner = user.id
    try:
        owned_run(db, owner, run_id)
    except ValueError as issue:
        raise _conflict(issue) from None
    cursor = after
    if last_event_id is not None:
        if not re.fullmatch(r"[0-9]{1,19}", last_event_id) or int(last_event_id) > MAX_EVENT_ID:
            raise HTTPException(422, "Last-Event-ID must be a nonnegative event sequence.")
        cursor = max(cursor, int(last_event_id))
    token = request.cookies.get("medha_session", "")
    digest = session_digest(token)
    key = _take_stream(owner)
    # Do not hold the request dependency's transaction/connection while streaming.
    db.close()

    async def generate():
        nonlocal cursor
        deadline = time.monotonic() + STREAM_MAX_SECONDS
        try:
            while time.monotonic() < deadline:
                if await request.is_disconnected():
                    return
                if not settings.agent_enabled:
                    yield _frame("error", {"run_id": run_id, "code": "agent_disabled"})
                    return
                with SessionLocal() as poll_db:
                    if not _session_valid(poll_db, token, digest, owner):
                        yield _frame("error", {"run_id": run_id, "code": "session_expired"})
                        return
                    try:
                        current = owned_run(poll_db, owner, run_id)
                    except ValueError:
                        yield _frame("error", {"run_id": run_id, "code": "run_unavailable"})
                        return
                    rows = list(poll_db.scalars(select(AgentEvent).where(
                        AgentEvent.run_id == run_id, AgentEvent.id > cursor,
                    ).order_by(AgentEvent.id).limit(STREAM_BATCH_SIZE)))
                    state = current.state
                    batch = [(row.id, row.kind, clean(poll_db, public_data(row.payload))) for row in rows]
                # Database work is complete before any socket backpressure wait.
                for event_id, kind, payload in batch:
                    if kind not in _EVENT_KINDS or not isinstance(payload, dict):
                        yield _frame("error", {"run_id": run_id, "code": "invalid_event"})
                        return
                    cursor = event_id
                    yield _frame(kind, {**payload, "run_id": run_id}, event_id=event_id)
                if len(batch) < STREAM_BATCH_SIZE and state in _TERMINAL_OR_IDLE:
                    return
                if not batch:
                    yield ": keep-alive\n\n"
                await asyncio.sleep(STREAM_POLL_SECONDS)
        finally:
            _release_stream(owner, key)

    return StreamingResponse(generate(), media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        background=BackgroundTask(_release_stream, owner, key))
