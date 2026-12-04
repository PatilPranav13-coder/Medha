"""The sandbox worker, not an image/candidate payload, binds test evidence."""
from __future__ import annotations

import asyncio
import copy

import pytest

from app.agent.service import content_hash, control_run
from app.sandbox.models import SandboxWorkspace
from app.sandbox.runner import PYTHON_IMAGE, SandboxResult
from app.sandbox.worker import SandboxWorker
from .test_sandbox_checks import check_record
from .test_sandbox_jobs import (
    claimed_run, database as sandbox_database, load_job, submit,
)

database = sandbox_database
TEST_SPEC = {"language": "python", "files": {"test_fixture.py": "# trusted inert queue fixture\n"},
             "command": ["python", "-m", "unittest", "discover"], "check_mode": "tests", "limits": {}}


class FakeCheckRunner:
    def __init__(self, result=None, effect=None):
        self.result = result or SandboxResult(0, checks=check_record())
        self.effect = effect
        self.calls = []
        self.cancelled = []

    async def run(self, language, files, command, limits, **kwargs):
        self.calls.append((language, dict(files), list(command), kwargs))
        if self.effect:
            self.effect()
        return self.result

    async def cancel(self, job_id):
        self.cancelled.append(job_id)


def test_worker_computes_artifact_and_command_binding_after_validating_helper_record(database, tmp_path):
    claim = claimed_run(database)
    job_id = submit(database, claim, specification=copy.deepcopy(TEST_SPEC))
    runner = FakeCheckRunner()
    worker = SandboxWorker(database, runner, tmp_path / "snapshots")
    assert asyncio.run(worker.process_one())
    job = load_job(database, job_id)
    assert job.state == "succeeded"
    checks = job.result["checks"]
    digest = content_hash(TEST_SPEC["files"])
    assert checks["binding"] == {"input_sha256": digest, "output_sha256": digest,
                                 "command_sha256": content_hash(TEST_SPEC["command"]), "image": PYTHON_IMAGE}
    assert job.result["workspace_revision"] == digest
    assert runner.calls[0][3]["check_mode"] == "tests"
    with database() as db:
        assert db.get(SandboxWorkspace, claim.run_id).revision == digest
    assert "binding" not in runner.result.checks


def test_modified_workspace_has_distinct_input_and_output_bindings(database, tmp_path):
    claim = claimed_run(database)
    job_id = submit(database, claim, specification=copy.deepcopy(TEST_SPEC))
    output = SandboxResult(0, checks=check_record(), changed_files={"changed.txt": "result"})
    runner = FakeCheckRunner(output)
    assert asyncio.run(SandboxWorker(database, runner, tmp_path / "snapshots").process_one())
    job = load_job(database, job_id)
    binding = job.result["checks"]["binding"]
    assert binding["input_sha256"] == content_hash(TEST_SPEC["files"])
    assert binding["output_sha256"] == content_hash({**TEST_SPEC["files"], "changed.txt": "result"})
    assert binding["output_sha256"] == job.result["workspace_revision"]
    assert binding["input_sha256"] != binding["output_sha256"]


@pytest.mark.parametrize("problem", ["missing", "forged_binding", "wrong_mode", "wrong_language", "false_pass", "wrong_exit"])
def test_worker_refuses_missing_or_forged_measurement_before_publishing_a_revision(database, tmp_path, problem):
    claim = claimed_run(database)
    job_id = submit(database, claim, specification=copy.deepcopy(TEST_SPEC))
    record = check_record()
    if problem == "missing":
        record = None
    elif problem == "forged_binding":
        record["binding"] = {"input_sha256": "0" * 64, "output_sha256": "0" * 64}
    elif problem == "wrong_mode":
        record["mode"] = "review"
    elif problem == "wrong_language":
        record["language"] = "node"
    elif problem == "false_pass":
        record["tests"].update(total=0, passed=0)
    runner = FakeCheckRunner(SandboxResult(1 if problem == "wrong_exit" else 0, checks=record))
    assert asyncio.run(SandboxWorker(database, runner, tmp_path / "snapshots").process_one())
    job = load_job(database, job_id)
    assert job.state == "failed"
    assert not job.result.get("checks")
    with database() as db:
        assert db.get(SandboxWorkspace, claim.run_id) is None


def test_ordinary_execution_cannot_smuggle_a_check_record(database, tmp_path):
    claim = claimed_run(database)
    spec = {"language": "python", "command": ["python", "main.py"], "files": {"main.py": "# inert fixture"}}
    job_id = submit(database, claim, specification=spec)
    runner = FakeCheckRunner()
    assert asyncio.run(SandboxWorker(database, runner, tmp_path / "snapshots").process_one())
    assert load_job(database, job_id).state == "failed"
    assert "check_mode" not in runner.calls[0][3]


def test_cancelled_run_cannot_publish_even_a_passing_measurement(database, tmp_path):
    claim = claimed_run(database)
    job_id = submit(database, claim, specification=copy.deepcopy(TEST_SPEC))

    def cancel_owner_run():
        with database() as db:
            control_run(db, "owner-one", claim.run_id, "cancel")

    runner = FakeCheckRunner(effect=cancel_owner_run)
    assert asyncio.run(SandboxWorker(database, runner, tmp_path / "snapshots").process_one())
    job = load_job(database, job_id)
    assert job.state == "cancelled"
    assert not job.result.get("checks")
    with database() as db:
        assert db.get(SandboxWorkspace, claim.run_id) is None


def test_timeout_record_keeps_partial_diagnostics_without_passing_checks(database, tmp_path):
    claim = claimed_run(database)
    job_id = submit(database, claim, specification=copy.deepcopy(TEST_SPEC))
    runner = FakeCheckRunner(SandboxResult(124, stderr="partial test output", error_code="timeout"))
    assert asyncio.run(SandboxWorker(database, runner, tmp_path / "snapshots").process_one())
    job = load_job(database, job_id)
    assert job.state == "failed" and job.result["stderr"] == "partial test output"
    assert job.result["checks"] is None and job.result["workspace_revision"] is None
