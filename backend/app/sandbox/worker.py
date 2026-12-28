"""The only application service with Docker authority; never imported to execute by HTTP routes."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import suppress
from dataclasses import asdict
import hashlib
import math

from sqlalchemy import select, update

from app.agent.models import AgentRun
from app.agent.queue import Claim, fenced_run, LostLease
from app.agent.service import canonical, clean, content_hash
from app.core.config import settings
from app.db import SessionLocal
from app.models import utc_now
from app.sandbox.jobs import JobClaim, LostJobLease, claim_job, job_active
from app.sandbox.checks import validate_checks
from app.sandbox.models import SandboxJob, SandboxWorkspace
from app.sandbox.runner import NODE_IMAGE, PYTHON_IMAGE, SandboxLimits
from app.sandbox.store import SnapshotStore
from app.sandbox.workspace import safe_relative_path, validate_files


def job_limits(spec: dict) -> SandboxLimits:
    limits = SandboxLimits(**spec.get("limits", {}))
    if (limits.workspace_bytes > 8 * 1024 * 1024 or limits.max_files > 128
            or limits.max_file_bytes > 1024 * 1024 or limits.max_output_bytes > 65_536):
        raise ValueError("sandbox_limits_exceeded")
    return limits


class SandboxWorker:
    def __init__(self, session_factory=SessionLocal, runner=None, storage_root=None,
                 poll_seconds: float = 0.1, lease_seconds: float = 30):
        self.session_factory = session_factory
        if runner is None:
            from app.sandbox.runner import DockerRunner
            runner = DockerRunner(docker_host=settings.sandbox_docker_host)
        self.runner = runner
        self.store = SnapshotStore(storage_root or settings.sandbox_storage_dir)
        self.poll_seconds = max(0.02, min(poll_seconds, 1))
        self.lease_seconds = lease_seconds

    async def process_one(self) -> bool:
        if not settings.agent_enabled or not settings.sandbox_enabled:
            return False
        claim = claim_job(self.session_factory, self.lease_seconds)
        if claim is None:
            return False
        # Each attempt has a different container identity. A delayed old worker
        # can only remove its own attempt, never a replacement's container.
        if claim.previous_token:
            if not await self._remove(claim.previous_token):
                self._failed(claim, "sandbox_cleanup_failed")
                return True
        cancel_event = asyncio.Event()
        task = asyncio.create_task(self.run_claim(claim, cancel_event))
        watch = asyncio.create_task(self._watch(claim, cancel_event))
        try:
            done, _ = await asyncio.wait({task, watch}, return_when=asyncio.FIRST_COMPLETED)
            if watch in done:
                cancel_event.set()
                removed = await self._remove(claim.token)
                task.cancel()
                with suppress(asyncio.CancelledError, LostJobLease, LostLease):
                    await task
                if removed:
                    self._cancelled(claim)
                else:
                    self._failed(claim, "sandbox_cleanup_failed")
                await watch
            else:
                await task
        finally:
            watch.cancel()
            with suppress(asyncio.CancelledError):
                await watch
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        return True

    async def _remove(self, token: str) -> bool:
        try:
            await asyncio.wait_for(self.runner.cancel(token), 5)
            return True
        except Exception:
            return False

    async def _watch(self, claim, cancel_event):
        while True:
            await asyncio.sleep(self.poll_seconds)
            try:
                with self.session_factory() as db:
                    if not settings.agent_enabled or not settings.sandbox_enabled:
                        raise LostJobLease()
                    job_active(db, claim, renew_seconds=self.lease_seconds)
            except (LostJobLease, LostLease):
                cancel_event.set()
                return

    def _load(self, claim):
        with self.session_factory() as db:
            row, run = job_active(db, claim)
            workspace = db.get(SandboxWorkspace, run.id)
            if workspace and workspace.user_id != run.user_id:
                raise ValueError("workspace_owner_mismatch")
            revision = workspace.revision if workspace else None
            db.expunge(row)
            db.expunge(run)
            return row, run, revision

    async def run_claim(self, claim: JobClaim, cancel_event: asyncio.Event | None = None) -> None:
        try:
            row, run, base_revision = self._load(claim)
            spec = row.specification
            if content_hash({"operation": row.operation, "specification": spec}) != row.specification_hash:
                raise ValueError("sandbox_specification_changed")
            limits = job_limits(spec)
            files = self.store.snapshot(run.user_id, run.id, base_revision)
            result = {}
            next_files = None
            if row.operation == "workspace_list":
                result = {"files": [{"path": path, "bytes": len(content.encode()),
                    "sha256": hashlib.sha256(content.encode()).hexdigest()} for path, content in sorted(files.items())]}
            elif row.operation == "workspace_read":
                path = safe_relative_path(spec["path"])
                if path == "NOTES.md" and path not in files:
                    # The per-run scratchpad is initialized empty on first access.
                    # This never overwrites owner/agent-authored notes.
                    files = {**files, "NOTES.md": ""}
                    next_files = files
                if path not in files:
                    raise ValueError("workspace_not_found")
                content = files[path]
                offset, length = spec.get("offset", 0), spec.get("length", 16_384)
                result = {"path": path, "content": content[offset:offset + length], "offset": offset,
                          "next_offset": min(len(content), offset + length), "total_characters": len(content),
                          "truncated": offset + length < len(content), "sha256": hashlib.sha256(content.encode()).hexdigest()}
            elif row.operation == "workspace_write":
                path = safe_relative_path(spec["path"])
                next_files = {**files, path: spec["content"]}
                result = {"path": path, "bytes": len(spec["content"].encode()),
                          "sha256": hashlib.sha256(spec["content"].encode()).hexdigest()}
            elif row.operation == "execute":
                initial = {**files, **spec.get("files", {})}
                validate_files(initial, max_bytes=limits.workspace_bytes, max_files=limits.max_files,
                               max_file_bytes=limits.max_file_bytes)
                check_options = {"check_mode": spec["check_mode"]} if "check_mode" in spec else {}
                output = await self.runner.run(spec["language"], initial, spec["command"], limits,
                                                job_id=claim.token, cancel_event=cancel_event, **check_options)
                result = asdict(output)
                if (type(output.exit_code) is not int or not isinstance(output.duration_seconds, (int, float))
                        or not math.isfinite(output.duration_seconds) or output.duration_seconds < 0):
                    raise ValueError("invalid_sandbox_result")
                for stream in ("stdout", "stderr"):
                    if not isinstance(result[stream], str):
                        raise ValueError("invalid_sandbox_result")
                    encoded = result[stream].encode("utf-8")
                    result[stream] = encoded[:limits.max_output_bytes].decode("utf-8", errors="ignore")
                    result[stream + "_truncated"] = bool(result[stream + "_truncated"] or len(encoded) > limits.max_output_bytes)
                changes = result.pop("changed_files")
                deleted = result["deleted_files"]
                if not isinstance(changes, dict) or not isinstance(deleted, list):
                    raise ValueError("invalid_sandbox_result")
                for path in deleted:
                    safe_relative_path(path)
                if not output.error_code:
                    next_files = {**initial, **changes}
                    for path in deleted:
                        next_files.pop(path, None)
                result["changed_files"] = [{"path": path, "bytes": len(value.encode()),
                    "sha256": hashlib.sha256(value.encode()).hexdigest()} for path, value in sorted(changes.items())]
                if "check_mode" in spec and not output.error_code:
                    checks = validate_checks(output.checks, spec["language"], spec["check_mode"])
                    failed = checks["tests"]["status"] == "fail" or checks["lint"]["status"] == "fail"
                    if output.exit_code != (1 if failed else 0):
                        raise ValueError("invalid_sandbox_result")
                    checks["binding"] = {"input_sha256": content_hash(initial), "output_sha256": content_hash(next_files),
                        "command_sha256": content_hash(spec["command"]),
                        "image": PYTHON_IMAGE if spec["language"] == "python" else NODE_IMAGE}
                    result["checks"] = checks
                elif output.checks is not None:
                    raise ValueError("invalid_sandbox_result")
            else:
                raise ValueError("invalid_sandbox_operation")
            # The returned files are untrusted even when the container reports success.
            if next_files is not None:
                next_files = validate_files(next_files, max_bytes=limits.workspace_bytes,
                    max_files=limits.max_files, max_file_bytes=limits.max_file_bytes)
            with self.session_factory() as db:
                if clean(db, next_files) != next_files:
                    raise ValueError("credential_content_rejected")
                result = clean(db, result)
            if len(canonical(result).encode()) > 240_000:
                raise ValueError("sandbox_result_limit")
            self._publish(claim, base_revision, next_files, result)
        except (LostJobLease, LostLease):
            if await self._remove(claim.token):
                self._cancelled(claim)
            else:
                self._failed(claim, "sandbox_cleanup_failed")
        except Exception:
            # Do not persist command, daemon or filesystem exception messages.
            removed = await self._remove(claim.token)
            self._failed(claim, "sandbox_failed" if removed else "sandbox_cleanup_failed")

    def _publish(self, claim, base_revision, files, result):
        with self.session_factory() as db:
            row, run = job_active(db, claim)
            current = fenced_run(db, Claim(run.id, row.agent_claim_token))
            # Fencing the parent precedes locking the job/workspace everywhere.
            locked = db.execute(update(SandboxJob).where(SandboxJob.id == row.id,
                SandboxJob.lease_token == claim.token, SandboxJob.state == "running",
                SandboxJob.cancel_requested.is_(False)).values(updated_at=utc_now()),
                execution_options={"synchronize_session": False})
            if locked.rowcount != 1:
                raise LostJobLease()
            db.expire_all()
            row = db.get(SandboxJob, claim.job_id)
            workspace = db.get(SandboxWorkspace, current.id)
            if workspace is None:
                workspace = SandboxWorkspace(run_id=current.id, user_id=current.user_id)
                db.add(workspace)
            if workspace.user_id != current.user_id or workspace.revision != base_revision:
                raise LostJobLease()
            if files is not None:
                # Files become visible only through this pointer. An interrupted stage
                # leaves an unreferenced directory, never a partially published workspace.
                workspace.revision = self.store.stage(current.user_id, current.id, files)
                workspace.updated_at = utc_now()
            row.result = {**result, "workspace_revision": workspace.revision}
            row.state = "failed" if result.get("error_code") or result.get("error") else "succeeded"
            row.completed_at = utc_now()
            row.lease_token = None
            row.lease_expires_at = None
            db.commit()
        # Reacquire the run lock before collecting superseded snapshots. The currently
        # published pointer may have advanced since the prior commit.
        with self.session_factory() as db:
            query = select(AgentRun).where(AgentRun.id == run.id)
            if db.bind.dialect.name == "postgresql":
                query = query.with_for_update()
            current = db.scalar(query)
            if current:
                db.execute(update(AgentRun).where(AgentRun.id == current.id).values(version=AgentRun.version + 1))
                workspace = db.get(SandboxWorkspace, current.id)
                self.store.collect(current.user_id, current.id, workspace.revision if workspace else None)
                db.commit()

    def _cancelled(self, claim):
        self._settle_error(claim, "cancelled", "sandbox_job_cancelled")

    def _failed(self, claim, code):
        self._settle_error(claim, "failed", code)

    def _settle_error(self, claim, state, code):
        with self.session_factory() as db:
            db.execute(update(SandboxJob).where(SandboxJob.id == claim.job_id,
                SandboxJob.lease_token == claim.token, SandboxJob.state == "running").values(
                state=state, result={"error": {"code": code}}, completed_at=utc_now(), lease_token=None,
                lease_expires_at=None), execution_options={"synchronize_session": False})
            db.commit()


async def serve(once: bool = False):
    if not settings.agent_enabled or not settings.sandbox_enabled:
        raise SystemExit("Enable MEDHA_AGENT_ENABLED and MEDHA_SANDBOX_ENABLED for this separate worker.")
    worker = SandboxWorker()
    while True:
        worked = await worker.process_one()
        if once:
            return
        if not worked:
            await asyncio.sleep(0.5)


async def serve_queues(queues: str, once: bool = False):
    if queues == "sandbox":
        await serve(once)
        return
    from app.factory.worker import serve as factory_worker
    if queues == "factory":
        await factory_worker("builder", once)
        return
    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(serve(once))
        tasks.create_task(factory_worker("builder", once))


def main():
    parser = argparse.ArgumentParser(description="Separate Docker-capable Nivaru sandbox worker.")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--queues", choices=("sandbox", "factory", "both"), default="sandbox")
    args = parser.parse_args()
    asyncio.run(serve_queues(args.queues, args.once))


if __name__ == "__main__":
    main()
