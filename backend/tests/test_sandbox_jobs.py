"""Owner-scoped sandbox jobs use durable claims without invoking Docker."""
from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from threading import Barrier

import pytest
from app.agent.models import AgentRun
from app.agent.queue import LostLease, claim_next
from app.agent.runtime import ToolError
from app.agent.schemas import RunCreate
from app.agent.service import control_run, create_run
from app.models import utc_now
from app.sandbox import jobs as jobs_module
from app.sandbox import worker as worker_module
from app.sandbox.client import SandboxClient
from app.sandbox.jobs import (
    JobClaim,
    LostJobLease,
    cancel_job,
    claim_job,
    enqueue,
    job_active,
)
from app.sandbox.models import SandboxJob, SandboxWorkspace
from app.sandbox.runner import SandboxResult
from app.sandbox.worker import SandboxWorker
from sqlalchemy import func, select

from .test_agent_queue import expire_claim, isolated_agent_database, new_run

EXECUTE = {"language": "python", "files": {"main.py": "print('fixture')"},
           "command": ["python", "main.py"], "limits": {}}


@pytest.fixture
def database(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs_module, "settings", replace(
        jobs_module.settings, agent_enabled=True, sandbox_enabled=True))
    monkeypatch.setattr(worker_module, "settings", replace(
        worker_module.settings, agent_enabled=True, sandbox_enabled=True))
    with isolated_agent_database(tmp_path) as factory:
        yield factory


def claimed_run(factory):
    run_id = new_run(factory)
    claim = claim_next(factory)
    assert claim.run_id == run_id
    return claim


def submit(factory, claim, *, action_id="action-one", operation="execute", specification=None):
    with factory() as db:
        return enqueue(db, "owner-one", claim.run_id, claim.token, action_id,
                       operation, EXECUTE if specification is None else specification).id


def load_job(factory, job_id):
    with factory() as db:
        row = db.get(SandboxJob, job_id)
        db.expunge(row)
        return row


def load_run(factory, run_id):
    with factory() as db:
        row = db.get(AgentRun, run_id)
        db.expunge(row)
        return row


def expire_job(factory, claim):
    with factory() as db:
        row = db.get(SandboxJob, claim.job_id)
        row.lease_expires_at = utc_now() - timedelta(seconds=1)
        db.commit()


def test_enqueue_requires_the_run_owner_even_with_a_valid_worker_token(database):
    claim = claimed_run(database)
    for owner, run_id in [("owner-two", claim.run_id), ("owner-one", "missing-run")]:
        with database() as db, pytest.raises(ValueError, match="not_found"):
            enqueue(db, owner, run_id, claim.token, "action-one", "execute", EXECUTE)
    with database() as db:
        assert db.scalar(select(func.count()).select_from(SandboxJob)) == 0


@pytest.mark.parametrize("setting", ["agent_enabled", "sandbox_enabled"])
def test_each_feature_flag_blocks_enqueue_without_a_job(database, monkeypatch, setting):
    claim = claimed_run(database)
    monkeypatch.setattr(jobs_module, "settings", replace(jobs_module.settings, **{setting: False}))
    with pytest.raises(ValueError, match="sandbox_disabled"):
        submit(database, claim)
    with database() as db:
        assert db.scalar(select(func.count()).select_from(SandboxJob)) == 0


@pytest.mark.parametrize("state", ["queued", "paused", "waiting_approval", "cancelled", "succeeded"])
def test_enqueue_requires_a_running_agent_claim(database, state):
    claim = claimed_run(database)
    with database() as db:
        db.get(AgentRun, claim.run_id).state = state
        db.commit()
    with pytest.raises(LostLease):
        submit(database, claim)


def test_old_agent_claim_cannot_enqueue_after_recovery(database):
    old = claimed_run(database)
    expire_claim(database, old)
    replacement = claim_next(database)
    with pytest.raises(LostLease):
        submit(database, old)
    assert submit(database, replacement)


@pytest.mark.parametrize("operation,specification", [
    ("host_shell", {}),
    ("execute", {**EXECUTE, "unexpected": True}),
    ("execute", {**EXECUTE, "language": "shell"}),
    ("execute", {**EXECUTE, "command": "python main.py"}),
    ("execute", {**EXECUTE, "command": []}),
    ("execute", {**EXECUTE, "command": ["python", 42]}),
    ("workspace_write", {"path": "NOTES.md", "content": 42}),
    ("workspace_list", {"path": "/"}),
])
def test_unknown_or_invalid_job_specifications_never_enter_the_queue(database, operation, specification):
    claim = claimed_run(database)
    with pytest.raises(ValueError, match="invalid_sandbox_specification"):
        submit(database, claim, operation=operation, specification=specification)
    with database() as db:
        assert db.scalar(select(func.count()).select_from(SandboxJob)) == 0


def test_stable_action_identity_returns_the_recorded_job_and_rejects_changed_inputs(database):
    claim = claimed_run(database)
    first_id = submit(database, claim)
    assert submit(database, claim) == first_id
    with pytest.raises(ValueError, match="action_conflict"):
        submit(database, claim, specification={**EXECUTE, "command": ["python", "different.py"]})
    with database() as db:
        assert db.scalar(select(func.count()).select_from(SandboxJob)) == 1
        row = db.get(SandboxJob, first_id)
        row.state = "succeeded"
        row.result = {"exit_code": 0, "stdout": "recorded"}
        db.commit()
    expire_claim(database, claim)
    replacement = claim_next(database)
    assert submit(database, replacement) == first_id
    row = load_job(database, first_id)
    assert row.result == {"exit_code": 0, "stdout": "recorded"}
    assert not row.cancel_requested


def test_recovered_agent_does_not_take_over_an_unfinished_old_action(database):
    old = claimed_run(database)
    job_id = submit(database, old)
    expire_claim(database, old)
    replacement = claim_next(database)
    assert submit(database, replacement) == job_id
    row = load_job(database, job_id)
    assert row.agent_claim_token == old.token
    assert row.cancel_requested


def test_simultaneous_retries_enqueue_one_stable_action(database):
    claim = claimed_run(database)
    barrier = Barrier(8)

    def compete(_index):
        barrier.wait(timeout=10)
        return submit(database, claim)

    with ThreadPoolExecutor(max_workers=8) as pool:
        job_ids = list(pool.map(compete, range(8)))
    assert len(set(job_ids)) == 1
    with database() as db:
        assert db.scalar(select(func.count()).select_from(SandboxJob)) == 1


def test_cancel_is_scoped_to_owner_job_and_requesting_agent_claim(database):
    old = claimed_run(database)
    old_id = submit(database, old)
    expire_claim(database, old)
    replacement = claim_next(database)
    replacement_id = submit(database, replacement, action_id="replacement-action")
    for owner, token in [("owner-two", replacement.token), ("owner-one", old.token)]:
        with database() as db:
            assert not cancel_job(db, owner, replacement_id, token)
    with database() as db:
        assert cancel_job(db, "owner-one", old_id, old.token)
    assert load_job(database, old_id).cancel_requested
    assert not load_job(database, replacement_id).cancel_requested
    with database() as db:
        assert cancel_job(db, "owner-one", replacement_id, replacement.token)


def test_concurrent_workers_claim_one_job_once(database):
    claim = claimed_run(database)
    job_id = submit(database, claim)
    barrier = Barrier(8)

    def compete(_index):
        barrier.wait(timeout=10)
        return claim_job(database)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(compete, range(8)))
    claims = [item for item in results if item is not None]
    assert len(claims) == 1
    assert claims[0].job_id == job_id
    assert load_job(database, job_id).attempts == 1


def test_live_jobs_serialize_a_workspace_without_blocking_other_runs(database):
    first = claimed_run(database)
    first_id = submit(database, first)
    second_id = submit(database, first, action_id="second-action")
    other = claimed_run(database)
    other_id = submit(database, other)
    assert claim_job(database).job_id == first_id
    assert claim_job(database).job_id == other_id
    assert claim_job(database) is None
    with database() as db:
        db.get(SandboxJob, first_id).state = "succeeded"
        db.commit()
    assert claim_job(database).job_id == second_id


def test_job_recovery_changes_fencing_identity_and_retains_stale_container_identity(database):
    agent_claim = claimed_run(database)
    job_id = submit(database, agent_claim)
    old = claim_job(database)
    assert old.previous_token is None
    expire_job(database, old)
    replacement = claim_job(database)
    assert replacement.job_id == job_id
    assert replacement.token != old.token
    assert replacement.previous_token == old.token
    with database() as db, pytest.raises(LostJobLease):
        job_active(db, old, renew_seconds=30)
    with database() as db:
        row, run = job_active(db, replacement, renew_seconds=30)
        assert row.attempts == 2
        assert run.id == agent_claim.run_id


@pytest.mark.parametrize("action", ["cancel", "pause"])
def test_owner_controls_invalidate_a_running_sandbox_job(database, action):
    agent_claim = claimed_run(database)
    submit(database, agent_claim)
    job_claim = claim_job(database)
    with database() as db:
        control_run(db, "owner-one", agent_claim.run_id, action)
    with database() as db, pytest.raises(LostJobLease):
        job_active(db, job_claim, renew_seconds=30)


def test_cancellation_request_invalidates_job_heartbeat(database):
    agent_claim = claimed_run(database)
    job_id = submit(database, agent_claim)
    job_claim = claim_job(database)
    with database() as db:
        assert cancel_job(db, "owner-one", job_id, agent_claim.token)
    with database() as db, pytest.raises(LostJobLease):
        job_active(db, job_claim, renew_seconds=30)


def test_client_timeout_requests_cancellation_of_its_exact_job(database):
    claim = claimed_run(database)
    client = SandboxClient(database, poll_seconds=0.02, max_wait_seconds=0.01)
    with pytest.raises(ToolError, match="tool_timeout"):
        asyncio.run(client.execute(load_run(database, claim.run_id), "action-one", "execute", EXECUTE))
    with database() as db:
        row = db.scalar(select(SandboxJob))
        assert row.cancel_requested
        assert row.agent_claim_token == claim.token
    assert not client._active[claim.run_id]


def test_client_returns_a_recorded_result_without_another_job(database):
    claim = claimed_run(database)
    job_id = submit(database, claim)
    result = {"exit_code": 0, "stdout": "recorded output"}
    with database() as db:
        row = db.get(SandboxJob, job_id)
        row.state, row.result = "succeeded", result
        db.commit()
    client = SandboxClient(database)
    assert asyncio.run(client.execute(load_run(database, claim.run_id), "action-one", "execute", EXECUTE)) == result
    with database() as db:
        assert db.scalar(select(func.count()).select_from(SandboxJob)) == 1
    assert not load_job(database, job_id).cancel_requested


def test_client_cancellation_never_targets_a_replacement_agents_job(database):
    old = claimed_run(database)
    client = SandboxClient(database, poll_seconds=0.02)

    async def exercise():
        task = asyncio.create_task(client.execute(load_run(database, old.run_id), "action-one", "execute", EXECUTE))

        async def wait_for_submission(action_id):
            while True:
                with database() as db:
                    job_id = db.scalar(select(SandboxJob.id).where(SandboxJob.action_id == action_id))
                if job_id:
                    return job_id
                await asyncio.sleep(0.005)

        old_id = await asyncio.wait_for(wait_for_submission("action-one"), timeout=2)
        expire_claim(database, old)
        replacement = claim_next(database)
        replacement_task = asyncio.create_task(client.execute(
            load_run(database, replacement.run_id), "replacement-action", "execute", EXECUTE))
        replacement_id = await asyncio.wait_for(wait_for_submission("replacement-action"), timeout=2)
        await client.cancel(old.run_id, claim_token=old.token)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert load_job(database, old_id).cancel_requested
        assert not load_job(database, replacement_id).cancel_requested
        replacement_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await replacement_task

    asyncio.run(exercise())


class FakeRunner:
    def __init__(self, result=None):
        self.result = result or SandboxResult(exit_code=0, stdout="fixture output")
        self.calls = []
        self.operations = []
        self.cancelled = []

    async def run(self, language, files, command, limits, *, workspace=None, job_id=None, cancel_event=None):
        self.calls.append({"language": language, "files": dict(files), "command": list(command),
                           "limits": limits, "workspace": workspace, "job_id": job_id,
                           "cancel_event": cancel_event})
        self.operations.append(("run", job_id))
        return self.result

    async def cancel(self, job_id):
        self.operations.append(("cancel", job_id))
        self.cancelled.append(job_id)


class SimulatedSandboxCrash(BaseException):
    """Represent process death, bypassing the worker's ordinary error handler."""


def sandbox_worker(factory, tmp_path, runner=None):
    return SandboxWorker(session_factory=factory, runner=runner or FakeRunner(),
                         storage_root=tmp_path / "sandbox-store", poll_seconds=0.02)


def current_snapshot(factory, worker, run_id):
    with factory() as db:
        workspace = db.get(SandboxWorkspace, run_id)
        revision = workspace.revision if workspace else None
    return revision, worker.store.snapshot("owner-one", run_id, revision)


def write_workspace(factory, worker, claim, path="NOTES.md", content="Pinned fixture notes."):
    action_id = "write-" + path.replace("/", "-").replace(".", "-")
    job_id = submit(factory, claim, operation="workspace_write", action_id=action_id,
                    specification={"path": path, "content": content})
    assert asyncio.run(worker.process_one())
    assert load_job(factory, job_id).state == "succeeded"
    return job_id


def test_workspace_operations_are_owner_scoped_and_do_not_execute_code(database, tmp_path):
    claim = claimed_run(database)
    runner = FakeRunner()
    worker = sandbox_worker(database, tmp_path, runner)
    content = "Persistent notes.\n" * 1200
    write_id = write_workspace(database, worker, claim, content=content)
    revision, snapshot = current_snapshot(database, worker, claim.run_id)
    assert snapshot == {"NOTES.md": content}
    assert load_job(database, write_id).result["workspace_revision"] == revision
    read_id = submit(database, claim, action_id="read-notes", operation="workspace_read",
                     specification={"path": "NOTES.md"})
    assert asyncio.run(worker.process_one())
    read = load_job(database, read_id)
    assert read.result["content"] == content[:16_384]
    assert read.result["truncated"] is True
    assert read.result["total_characters"] == len(content)
    assert read.result["workspace_revision"] == revision
    list_id = submit(database, claim, action_id="list-notes", operation="workspace_list", specification={})
    assert asyncio.run(worker.process_one())
    listed = load_job(database, list_id).result["files"]
    assert [(item["path"], item["bytes"]) for item in listed] == [("NOTES.md", len(content.encode()))]
    assert runner.calls == []


def test_execution_uses_a_snapshot_and_atomically_publishes_only_validated_changes(database, tmp_path):
    claim = claimed_run(database)
    runner = FakeRunner(SandboxResult(exit_code=0, stdout="ok", changed_files={"answer.txt": "42"},
                                      deleted_files=["NOTES.md"]))
    worker = sandbox_worker(database, tmp_path, runner)
    write_workspace(database, worker, claim)
    base_revision, _ = current_snapshot(database, worker, claim.run_id)
    job_id = submit(database, claim)
    assert asyncio.run(worker.process_one())
    row = load_job(database, job_id)
    revision, files = current_snapshot(database, worker, claim.run_id)
    assert row.state == "succeeded"
    assert revision != base_revision
    assert row.result["workspace_revision"] == revision
    assert files == {"main.py": EXECUTE["files"]["main.py"], "answer.txt": "42"}
    assert runner.calls[0]["files"] == {"NOTES.md": "Pinned fixture notes.", **EXECUTE["files"]}
    assert runner.calls[0]["workspace"] is None
    assert runner.calls[0]["job_id"] != job_id
    assert row.result["changed_files"][0]["path"] == "answer.txt"
    assert set(row.result["changed_files"][0]) == {"path", "bytes", "sha256"}


def test_docker_unavailability_fails_closed_and_keeps_previous_workspace(database, tmp_path):
    claim = claimed_run(database)
    runner = FakeRunner(SandboxResult(exit_code=125, stdout="partial result", error_code="unavailable",
                                      changed_files={"unpublished.txt": "must not persist"}))
    worker = sandbox_worker(database, tmp_path, runner)
    write_workspace(database, worker, claim)
    before = current_snapshot(database, worker, claim.run_id)
    job_id = submit(database, claim)
    assert asyncio.run(worker.process_one())
    row = load_job(database, job_id)
    assert row.state == "failed"
    assert row.result["exit_code"] == 125
    assert row.result["error_code"] == "unavailable"
    assert row.result["stdout"] == "partial result"
    assert current_snapshot(database, worker, claim.run_id) == before
    assert len(runner.calls) == 1


@pytest.mark.parametrize("setting", ["agent_enabled", "sandbox_enabled"])
def test_disabled_worker_leaves_jobs_unclaimed(database, tmp_path, monkeypatch, setting):
    claim = claimed_run(database)
    job_id = submit(database, claim)
    runner = FakeRunner()
    worker = sandbox_worker(database, tmp_path, runner)
    monkeypatch.setattr(worker_module, "settings", replace(worker_module.settings, **{setting: False}))
    assert not asyncio.run(worker.process_one())
    assert load_job(database, job_id).state == "queued"
    assert runner.calls == []


@pytest.mark.parametrize("action", ["pause", "cancel"])
def test_owner_control_stops_a_blocked_runner_promptly_without_publication(database, tmp_path, action):
    claim = claimed_run(database)

    class BlockingRunner(FakeRunner):
        async def run(self, *args, **kwargs):
            await super().run(*args, **kwargs)
            started.set()
            await asyncio.Event().wait()
            return self.result

    runner = BlockingRunner(SandboxResult(exit_code=0, changed_files={"must-not-appear": "content"}))
    worker = sandbox_worker(database, tmp_path, runner)
    job_id = submit(database, claim)

    async def exercise():
        nonlocal started
        started = asyncio.Event()
        task = asyncio.create_task(worker.process_one())
        await asyncio.wait_for(started.wait(), timeout=2)
        before = time.monotonic()
        with database() as db:
            control_run(db, "owner-one", claim.run_id, action)
        assert await asyncio.wait_for(task, timeout=2)
        assert time.monotonic() - before < 2
        assert runner.calls[0]["cancel_event"].is_set()
        assert runner.calls[0]["job_id"] in runner.cancelled

    started = None
    asyncio.run(exercise())
    assert load_job(database, job_id).state == "cancelled"
    assert current_snapshot(database, worker, claim.run_id) == (None, {})


def test_recovery_removes_the_old_attempt_before_starting_a_new_container(database, tmp_path):
    agent_claim = claimed_run(database)
    job_id = submit(database, agent_claim)
    stale = claim_job(database)
    expire_job(database, stale)
    runner = FakeRunner()
    worker = sandbox_worker(database, tmp_path, runner)
    assert asyncio.run(worker.process_one())
    assert runner.operations[0] == ("cancel", stale.token)
    assert runner.operations[1][0] == "run"
    assert runner.operations[1][1] != stale.token
    assert load_job(database, job_id).attempts == 2
    assert load_job(database, job_id).state == "succeeded"


def test_failed_stale_container_cleanup_prevents_new_execution(database, tmp_path):
    agent_claim = claimed_run(database)
    job_id = submit(database, agent_claim)
    stale = claim_job(database)
    expire_job(database, stale)

    class CleanupFailure(FakeRunner):
        async def cancel(self, job_id):
            await super().cancel(job_id)
            raise RuntimeError("Fixture cleanup failure")

    runner = CleanupFailure()
    worker = sandbox_worker(database, tmp_path, runner)
    assert asyncio.run(worker.process_one())
    assert runner.calls == []
    assert load_job(database, job_id).state == "failed"
    assert load_job(database, job_id).result == {"error": {"code": "sandbox_cleanup_failed"}}
    assert current_snapshot(database, worker, agent_claim.run_id) == (None, {})


def test_stale_worker_cannot_publish_or_cancel_a_replacement_result(database, tmp_path):
    agent_claim = claimed_run(database)
    job_id = submit(database, agent_claim)
    stale = claim_job(database)
    expire_job(database, stale)
    replacement = claim_job(database)
    worker = sandbox_worker(database, tmp_path)
    asyncio.run(worker.run_claim(replacement))
    before = current_snapshot(database, worker, agent_claim.run_id)
    recorded = load_job(database, job_id).result
    with pytest.raises(LostJobLease):
        worker._publish(stale, None, {"bad.txt": "stale result"}, {"exit_code": 0})
    worker._cancelled(stale)
    worker._failed(stale, "stale_failure")
    assert load_job(database, job_id).state == "succeeded"
    assert load_job(database, job_id).result == recorded
    assert current_snapshot(database, worker, agent_claim.run_id) == before


def test_crash_after_staging_rolls_back_both_job_completion_and_workspace_pointer(database, tmp_path, monkeypatch):
    agent_claim = claimed_run(database)
    runner = FakeRunner(SandboxResult(exit_code=0, changed_files={"one.txt": "one", "two.txt": "two"}))
    worker = sandbox_worker(database, tmp_path, runner)
    write_workspace(database, worker, agent_claim)
    before = current_snapshot(database, worker, agent_claim.run_id)
    job_id = submit(database, agent_claim)
    stage = worker.store.stage
    crashed = False

    def stage_then_crash(*args, **kwargs):
        nonlocal crashed
        revision = stage(*args, **kwargs)
        if not crashed:
            crashed = True
            raise SimulatedSandboxCrash()
        return revision

    monkeypatch.setattr(worker.store, "stage", stage_then_crash)
    with pytest.raises(SimulatedSandboxCrash):
        asyncio.run(worker.process_one())
    unfinished = load_job(database, job_id)
    assert unfinished.state == "running"
    assert unfinished.result is None
    assert current_snapshot(database, worker, agent_claim.run_id) == before
    stale = JobClaim(job_id, unfinished.lease_token)
    expire_job(database, stale)
    assert asyncio.run(worker.process_one())
    completed = load_job(database, job_id)
    revision, snapshot = current_snapshot(database, worker, agent_claim.run_id)
    assert completed.state == "succeeded"
    assert completed.result["workspace_revision"] == revision
    assert snapshot == {**before[1], **EXECUTE["files"], "one.txt": "one", "two.txt": "two"}
    assert stale.token in runner.cancelled
    directory = worker.store.directory("owner-one", agent_claim.run_id)
    assert [item.name for item in directory.iterdir()] == [revision]


def test_workspace_revision_compare_prevents_publication_over_newer_files(database, tmp_path):
    agent_claim = claimed_run(database)
    worker = sandbox_worker(database, tmp_path)
    write_workspace(database, worker, agent_claim)
    stale_revision, _ = current_snapshot(database, worker, agent_claim.run_id)
    submit(database, agent_claim)
    job_claim = claim_job(database)
    newer = worker.store.stage("owner-one", agent_claim.run_id, {"new.txt": "newer approved files"})
    with database() as db:
        db.get(SandboxWorkspace, agent_claim.run_id).revision = newer
        db.commit()
    with pytest.raises(LostJobLease):
        worker._publish(job_claim, stale_revision, {"stale.txt": "do not publish"}, {"exit_code": 0})
    assert current_snapshot(database, worker, agent_claim.run_id) == (newer, {"new.txt": "newer approved files"})


def test_tampered_job_specification_is_never_executed(database, tmp_path):
    agent_claim = claimed_run(database)
    job_id = submit(database, agent_claim)
    with database() as db:
        db.get(SandboxJob, job_id).specification = {**EXECUTE, "command": ["python", "tampered.py"]}
        db.commit()
    runner = FakeRunner()
    worker = sandbox_worker(database, tmp_path, runner)
    assert asyncio.run(worker.process_one())
    assert runner.calls == []
    assert load_job(database, job_id).result == {"error": {"code": "sandbox_failed"}}


@pytest.mark.parametrize("specification", [
    {**EXECUTE, "files": {"../escape": "unsafe"}},
    {**EXECUTE, "files": {"/absolute": "unsafe"}},
    {**EXECUTE, "limits": {"memory_mb": 4096}},
    {**EXECUTE, "limits": {"max_files": 1}, "files": {"one": "1", "two": "2"}},
])
def test_unsafe_inputs_or_limits_are_rejected_before_runner_execution(database, tmp_path, specification):
    agent_claim = claimed_run(database)
    with pytest.raises(ValueError):
        submit(database, agent_claim, specification=specification)
    runner = FakeRunner()
    worker = sandbox_worker(database, tmp_path, runner)
    assert not asyncio.run(worker.process_one())
    assert runner.calls == []
    with database() as db:
        assert db.scalar(select(func.count()).select_from(SandboxJob)) == 0
    assert current_snapshot(database, worker, agent_claim.run_id) == (None, {})


@pytest.mark.parametrize("result", [
    SandboxResult(exit_code=0, changed_files={"../escape": "unsafe"}),
    SandboxResult(exit_code=0, changed_files={"file.txt": 42}),
    SandboxResult(exit_code=0, changed_files={"large.txt": "x" * (1024 * 1024 + 1)}),
    SandboxResult(exit_code=0, changed_files={f"file-{i}": "content" for i in range(129)}),
    SandboxResult(exit_code=0, deleted_files=["../outside"]),
])
def test_untrusted_runner_files_cannot_escape_or_partially_modify_workspace(database, tmp_path, result):
    agent_claim = claimed_run(database)
    worker = sandbox_worker(database, tmp_path, FakeRunner(result))
    write_workspace(database, worker, agent_claim)
    before = current_snapshot(database, worker, agent_claim.run_id)
    job_id = submit(database, agent_claim)
    assert asyncio.run(worker.process_one())
    assert load_job(database, job_id).state == "failed"
    assert current_snapshot(database, worker, agent_claim.run_id) == before
    assert not (tmp_path / "escape").exists()


def test_corrupt_workspace_owner_fails_closed_without_execution(database, tmp_path):
    agent_claim = claimed_run(database)
    job_id = submit(database, agent_claim)
    with database() as db:
        db.add(SandboxWorkspace(run_id=agent_claim.run_id, user_id="owner-two"))
        db.commit()
    runner = FakeRunner()
    worker = sandbox_worker(database, tmp_path, runner)
    assert asyncio.run(worker.process_one())
    assert runner.calls == []
    assert load_job(database, job_id).result == {"error": {"code": "sandbox_failed"}}


def test_worker_truncates_utf8_output_to_the_per_job_byte_limit(database, tmp_path):
    claim = claimed_run(database)
    runner = FakeRunner(SandboxResult(exit_code=0, stdout="🧪" * 1000, stderr="é" * 1000))
    worker = sandbox_worker(database, tmp_path, runner)
    job_id = submit(database, claim, specification={**EXECUTE, "limits": {"max_output_bytes": 1024}})
    assert asyncio.run(worker.process_one())
    row = load_job(database, job_id)
    assert row.state == "succeeded"
    for name in ("stdout", "stderr"):
        assert len(row.result[name].encode("utf-8")) <= 1024
        assert row.result[name + "_truncated"] is True
        assert "\ufffd" not in row.result[name]


def test_worker_preserves_prior_runner_truncation_flags(database, tmp_path):
    claim = claimed_run(database)
    runner = FakeRunner(SandboxResult(exit_code=0, stdout="partial", stderr="partial",
                                      stdout_truncated=True, stderr_truncated=True))
    worker = sandbox_worker(database, tmp_path, runner)
    job_id = submit(database, claim)
    assert asyncio.run(worker.process_one())
    row = load_job(database, job_id)
    assert row.result["stdout_truncated"] is True
    assert row.result["stderr_truncated"] is True
    assert row.result["stdout"] == row.result["stderr"] == "partial"


@pytest.mark.parametrize("result", [
    SandboxResult(exit_code="0"),
    SandboxResult(exit_code=0, duration_seconds=float("nan")),
    SandboxResult(exit_code=0, duration_seconds=-1),
    SandboxResult(exit_code=0, stdout=["invalid output type"]),
])
def test_malformed_runner_results_fail_closed_without_publication(database, tmp_path, result):
    claim = claimed_run(database)
    worker = sandbox_worker(database, tmp_path, FakeRunner(result))
    job_id = submit(database, claim)
    assert asyncio.run(worker.process_one())
    row = load_job(database, job_id)
    assert row.state == "failed"
    assert row.result == {"error": {"code": "sandbox_failed"}}
    assert current_snapshot(database, worker, claim.run_id) == (None, {})


def test_another_owners_run_cannot_read_the_first_owners_workspace(database, tmp_path):
    owner_one = claimed_run(database)
    worker = sandbox_worker(database, tmp_path)
    write_workspace(database, worker, owner_one)
    with database() as db:
        second_id = create_run(db, "owner-two", RunCreate(goal="Read my own workspace.")).id
    owner_two = claim_next(database)
    assert owner_two.run_id == second_id
    with database() as db:
        job_id = enqueue(db, "owner-two", second_id, owner_two.token, "read-notes",
                         "workspace_read", {"path": "NOTES.md"}).id
    assert asyncio.run(worker.process_one())
    row = load_job(database, job_id)
    assert row.state == "succeeded"
    assert row.result["content"] == ""
    with database() as db:
        second_workspace = db.get(SandboxWorkspace, second_id)
        assert second_workspace.user_id == "owner-two"
        assert second_workspace.revision == row.result["workspace_revision"]
        assert worker.store.snapshot("owner-two", second_id, second_workspace.revision) == {"NOTES.md": ""}
    assert current_snapshot(database, worker, owner_one.run_id)[1] == {"NOTES.md": "Pinned fixture notes."}
    assert worker.store.directory("owner-one", owner_one.run_id) != worker.store.directory("owner-two", second_id)
