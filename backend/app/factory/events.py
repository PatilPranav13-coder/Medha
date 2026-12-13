"""Resumable streams of committed Factory events, with session and ownership rechecks."""
import asyncio
import json
import time
from typing import Annotated

from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from starlette.background import BackgroundTask

from app.agent.router import (MAX_EVENT_ID, STREAM_BATCH_SIZE, STREAM_MAX_SECONDS, STREAM_POLL_SECONDS,
                              _limit, _release_stream, _session_valid, _take_stream)
from app.core.security import session_digest
from app.db import SessionLocal
from app.factory.models import FactoryEvent, FactoryRun
from app.factory.router import Db, Owner, owned
from app.factory.state import event_view

router = APIRouter(prefix="/api/projects/{project_id}/factory", tags=["App Developer"])


@router.get("/{run_id}/events")
def stream(project_id: str, run_id: str, request: Request, db: Db, user: Owner,
           after: int = Query(0, ge=0, le=MAX_EVENT_ID),
           last_event_id: Annotated[str | None, Header(max_length=19)] = None):
    owner = user.id
    owned(db, project_id, run_id, owner, FactoryRun.id)
    _limit(owner, "events")
    if last_event_id and (not last_event_id.isascii() or not last_event_id.isdecimal() or int(last_event_id) > MAX_EVENT_ID):
        raise HTTPException(422, "Invalid event cursor.")
    cursor = max(after, int(last_event_id or "0"))
    token = request.cookies.get("medha_session", "")
    digest = session_digest(token)
    key = _take_stream(owner)
    db.close()

    async def frames():
        nonlocal cursor
        try:
            until = time.monotonic() + STREAM_MAX_SECONDS
            while time.monotonic() < until and not await request.is_disconnected():
                with SessionLocal() as poll:
                    if not _session_valid(poll, token, digest, owner):
                        return
                    try:
                        run = owned(poll, project_id, run_id, owner, FactoryRun.status)
                    except HTTPException:
                        return
                    status = run.status
                    rows = poll.scalars(select(FactoryEvent).where(FactoryEvent.run_id == run_id, FactoryEvent.id > cursor)
                                        .order_by(FactoryEvent.id).limit(STREAM_BATCH_SIZE))
                    batch = [event_view(row, project_id) for row in rows]
                for item in batch:
                    cursor = item["id"]
                    yield f"id: {cursor}\nevent: factory\ndata: {json.dumps(item, ensure_ascii=False)}\n\n"
                if len(batch) < STREAM_BATCH_SIZE and status in {"paused", "awaiting_approval", "blocked", "cancelled", "failed", "completed"}:
                    return
                if not batch:
                    yield ": keep-alive\n\n"
                await asyncio.sleep(STREAM_POLL_SECONDS)
        finally:
            _release_stream(owner, key)

    return StreamingResponse(frames(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
                             background=BackgroundTask(_release_stream, owner, key))
