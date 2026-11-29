"""Agent-side queue client. It has no Docker client or container authority."""
from __future__ import annotations

import asyncio
import time

from app.agent.runtime import ToolError
from app.db import SessionLocal
from app.sandbox.jobs import TERMINAL, cancel_job, enqueue
from app.sandbox.models import SandboxJob


class SandboxClient:
    def __init__(self, session_factory=SessionLocal, poll_seconds: float = 0.1, max_wait_seconds: float = 180):
        self.session_factory = session_factory
        self.poll_seconds = max(0.02, min(poll_seconds, 1))
        self.max_wait_seconds = max_wait_seconds
        self._active: dict[str, set[tuple[str, str, str]]] = {}

    async def execute(self, run, action_id: str, operation: str, specification: dict) -> dict:
        try:
            with self.session_factory() as db:
                row = enqueue(db, run.user_id, run.id, run.lease_token, action_id, operation, specification)
                job_id, request_token = row.id, row.agent_claim_token
        except ValueError:
            raise ToolError("tool_unavailable") from None
        item = (run.user_id, job_id, request_token)
        self._active.setdefault(run.id, set()).add(item)
        done = False
        started = time.monotonic()
        try:
            while time.monotonic() - started < self.max_wait_seconds:
                with self.session_factory() as db:
                    row = db.get(SandboxJob, job_id)
                    if row is None or row.user_id != run.user_id or row.run_id != run.id:
                        raise ToolError("tool_unavailable")
                    if row.state in TERMINAL:
                        done = True
                        return row.result or {"error": {"code": "sandbox_job_cancelled"}}
                await asyncio.sleep(self.poll_seconds)
            raise ToolError("tool_timeout")
        finally:
            if not done:
                with self.session_factory() as db:
                    cancel_job(db, *item)
            self._active.get(run.id, set()).discard(item)

    async def cancel(self, run_id: str, claim_token: str | None = None) -> None:
        # Never cancel by run alone: a stale agent must not stop its replacement.
        for item in tuple(self._active.get(run_id, set())):
            if claim_token is not None and item[2] != claim_token:
                continue
            with self.session_factory() as db:
                cancel_job(db, *item)
