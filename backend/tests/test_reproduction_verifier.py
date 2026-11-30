"""Real worker verification with scripted models and queued sandbox fixtures.

The fake runner returns explicit measurements. Candidate source is copied as
text and is never imported or executed on the test host.
"""
from __future__ import annotations

import asyncio
import copy
from dataclasses import replace
from decimal import Decimal
import json

import pytest
from sqlalchemy import func, select

from app.agent import context_manager, worker as worker_module
from app.agent.models import AgentRun
from app.agent.replay import replay_run
from app.agent.schemas import ApprovalRequest
from app.agent.service import approve_run, content_hash, run_view
from app.agent.tools import builtins, registry
from app.agent.tools.policy import configure_allowance
from app.agent.verify import offline
from app.agent.verify.models import AgentVerification
from app.agent.verify.types import VerificationContext
from app.agent.worker import AgentWorker
from app.gateway.models import ModelProfile, UsageEntry
from app.gateway.types import GatewayEvent
from app.models import Document, DocumentChunk, Project, utc_now
from app.reproduction import contracts
from app.reproduction.verifier import reproduction_check
from app.sandbox import jobs as sandbox_jobs, worker as sandbox_worker
from app.sandbox.models import SandboxJob, SandboxWorkspace
from app.sandbox.runner import SandboxResult
from app.sandbox.worker import SandboxWorker

from .test_agent_context_retrieval import add_document
from .test_agent_queue import isolated_agent_database, new_run
from .test_agent_verify_worker import check_fixture, drive
from .test_agent_worker import ScriptedGateway, load, plan_events, text_events, tool_events
from .test_reproduction_contracts import (ANALYSIS_FIXTURE, contract_arguments, example_contract,
                                          result_from_config, valid_result)


def context(contract, result=None, **changes):
    files = {**contract["seed_files"], "analysis.py": ANALYSIS_FIXTURE.read_text(),
             "result.json": json.dumps(valid_result(contract) if result is None else result)}
    candidate = "The source-bound result is ready for the approved checks."
    values = {"candidate": candidate, "user_id": "owner-one", "run_id": "run-one",
              "project_id": "owned-project", "criteria_hash": content_hash(contract["required_criteria"]),
              "candidate_hash": content_hash(candidate), "workspace_hash": content_hash(files), "files": files,
              "file_hashes": {name: contracts.text_hash(text) for name, text in files.items()}}
    return VerificationContext(**{**values, **changes})


def arguments(contract):
    return next(item["arguments"] for item in contract["required_criteria"]
                if item["verifier"] == "reproduction_check")


@pytest.mark.parametrize("method", ["csv_summary", "linear_regression"])
def test_source_contract_and_independent_numeric_check_both_pass(method):
    contract = example_contract(method)
    ctx = context(contract)
    outcome = reproduction_check(ctx, arguments(contract), contract)
    assert outcome.status == "pass" and outcome.code == "reproduction_contract_pass"
    assert outcome.evidence["binding_sha256"] == contract["binding_sha256"]
    assert outcome.evidence["paper_comparison"]["status"] == "matched"
    assert offline.numeric_check(ctx, contracts.numeric_arguments(contract)).status == "pass"


@pytest.mark.parametrize("path", ["data.csv", "config.json", "tests/test_reproduction.py"])
def test_current_workspace_read_cannot_legitimize_a_changed_frozen_seed(path):
    contract = example_contract()
    ctx = context(contract)
    files = {**ctx.files, path: ctx.files[path] + "\n"}
    hashes = {**ctx.file_hashes, path: contracts.text_hash(files[path])}
    outcome = reproduction_check(replace(ctx, files=files, file_hashes=hashes), arguments(contract), contract)
    assert outcome.status == "fail" and outcome.code == "reproduction_source_changed"
    assert outcome.evidence["path"] == path


@pytest.mark.parametrize("path", contracts.REQUIRED_PATHS)
def test_missing_required_artifact_remains_inconclusive(path):
    contract = example_contract()
    ctx = context(contract)
    files = {name: value for name, value in ctx.files.items() if name != path}
    result = reproduction_check(replace(ctx, files=files), arguments(contract), contract)
    assert result.status == "inconclusive" and result.code == "reproduction_artifact_unavailable"


@pytest.mark.parametrize("case", ["candidate", "workspace", "read", "arguments", "contract"])
def test_stale_or_forged_source_context_never_passes(case):
    contract = example_contract()
    ctx, args = context(contract), arguments(contract)
    if case == "candidate":
        ctx = replace(ctx, candidate_hash="0" * 64)
    elif case == "workspace":
        ctx = replace(ctx, workspace_hash=None)
    elif case == "read":
        ctx = replace(ctx, file_hashes={})
    elif case == "arguments":
        args = {**args, "skip": True}
    else:
        contract = {**contract, "binding_sha256": "0" * 64}
    assert reproduction_check(ctx, args, contract).status == "inconclusive"


@pytest.mark.parametrize("case", ["units", "source", "quote", "analysis"])
def test_invalid_declared_result_or_empty_program_fails(case):
    contract = example_contract()
    result = valid_result(contract)
    if case == "units":
        result["units"]["mean"] = "cm"
    elif case == "source":
        result["source_binding"]["sha256"] = "0" * 64
    elif case == "quote":
        result["citations"][0]["quote"] = "Fabricated result."
    ctx = context(contract, result)
    if case == "analysis":
        ctx = replace(ctx, files={**ctx.files, "analysis.py": " "},
                      file_hashes={**ctx.file_hashes, "analysis.py": contracts.text_hash(" ")})
    assert reproduction_check(ctx, arguments(contract), contract).status == "fail"


def test_correct_arithmetic_with_a_different_paper_target_is_still_computationally_valid():
    source = contract_arguments()
    source["target"]["value"] = 50
    contract = contracts.build_contract(**source)
    ctx = context(contract)
    outcome = reproduction_check(ctx, arguments(contract), contract)
    assert outcome.status == "pass" and outcome.evidence["paper_comparison"]["status"] == "different"
    assert offline.numeric_check(ctx, contracts.numeric_arguments(contract)).status == "pass"


def test_result_schema_pass_cannot_substitute_for_independent_numeric_verification():
    contract = example_contract()
    result = valid_result(contract)
    result["metrics"]["mean"] = 99
    ctx = context(contract, result)
    assert reproduction_check(ctx, arguments(contract), contract).status == "pass"
    assert offline.numeric_check(ctx, contracts.numeric_arguments(contract)).status == "fail"


def enable_worker_fixtures(monkeypatch):
    """Shared with publication API tests; this enables fakes, never a provider."""
    for module in (worker_module, context_manager, registry, builtins, sandbox_jobs, sandbox_worker):
        monkeypatch.setattr(module, "settings", replace(module.settings, agent_enabled=True, sandbox_enabled=True))


@pytest.fixture
def database(tmp_path, monkeypatch):
    enable_worker_fixtures(monkeypatch)
    with isolated_agent_database(tmp_path) as factory:
        with factory() as db:
            db.add(Project(id="owned-project", user_id="owner-one", name="Reproduction"))
            db.add(ModelProfile(id="reproduction-fixture", provider="openai_compat", model="fixture",
                base_url="http://fixture.invalid/v1", tier="standard", context_window=65536,
                max_output_tokens=4096, enabled=True))
            configure_allowance(db, "owner-one", ["workspace_read", "workspace_list", "run_python", "run_tests"],
                                ["workspace:read", "sandbox:execute"])
            db.commit()
        yield factory


class ThreeCheckRunner:
    def __init__(self, contract=None, *, corrupt_metric=False):
        self.calls = []
        self.contract = contract
        self.corrupt_metric = corrupt_metric

    async def run(self, language, files, command, limits, **options):
        self.calls.append({"language": language, "files": files, "command": command, "options": options})
        if options.get("check_mode") is None:
            assert language == "python" and list(command) == ["python", "analysis.py"]
            assert self.contract is not None and "result.json" not in files
            assert all(files.get(name) == text for name, text in self.contract["seed_files"].items())
            assert files["analysis.py"] == ANALYSIS_FIXTURE.read_text()
            # Reviewed deterministic application math supplies fake measurements;
            # the model's analysis.py remains text and is never run on the host.
            result = result_from_config(json.loads(files["config.json"]), files["data.csv"])
            if self.corrupt_metric:
                result["metrics"][self.contract["target"]["metric"]] = 99
            return SandboxResult(exit_code=0, stdout="Deterministic fixture output; candidate not executed.",
                                 changed_files={"result.json": json.dumps(result)})
        assert options["check_mode"] == "review" and list(command) == contracts.TEST_COMMAND
        checks = check_fixture("review")
        checks["tests"].update(total=3, passed=3)
        checks["lint"]["checked_files"] = 2
        return SandboxResult(exit_code=0, stdout="Three deterministic fixture measurements.", checks=checks)

    async def cancel(self, _job_id):
        return None


class LedgerFixtureGateway(ScriptedGateway):
    """Clearly marked gateway fixtures support real publication accounting rows."""
    def __init__(self, factory, replies):
        super().__init__(replies)
        self.factory = factory

    async def stream(self, user_id, run_id, request, **policy):
        with self.factory() as db:
            row = UsageEntry(user_id=user_id, run_id=run_id, profile_id=policy["profile_id"],
                task_type=policy["task_type"], input_tokens=50, output_tokens=20,
                estimated_cost_usd=Decimal("0.000002"), outcome="succeeded",
                accounting_quality="fixture", completed_at=utc_now())
            db.add(row)
            db.commit()
        async for event in super().stream(user_id, run_id, request, **policy):
            if event.type == "stop":
                yield GatewayEvent("usage", {"input_tokens": 50, "output_tokens": 20})
                yield GatewayEvent("stop", {**event.data, "profile_id": policy["profile_id"]})
            else:
                yield event


def approve_owned(factory, run_id):
    with factory() as db:
        run = db.get(AgentRun, run_id)
        approve_run(db, run.user_id, run_id, ApprovalRequest(approval_hash=run.pending_approval["approval_hash"]))


def complete_reproduction_fixture(factory, storage_root, run_id, contract, *, corrupt_metric=False,
                                  generate_program=False):
    """Drive actual verifiers/jobs for an existing run; return gateway and runner.

    Call enable_worker_fixtures first. The run must have a configured fixture
    profile, owned stored paper passage, and exact required tool permissions.
    The default stages source text for verifier-focused tests. generate_program
    instead lets a scripted tool call create the workspace after exact approval.
    Both paths use fake measurements and never execute the candidate program.
    """
    result = valid_result(contract)
    if corrupt_metric:
        result["metrics"][contract["target"]["metric"]] = 99
    source_files = {**contract["seed_files"], "analysis.py": ANALYSIS_FIXTURE.read_text()}
    files = {**source_files, "result.json": json.dumps(result)}
    runner = ThreeCheckRunner(contract, corrupt_metric=corrupt_metric)
    sandbox = SandboxWorker(factory, runner=runner, storage_root=storage_root, poll_seconds=0.02)
    with factory() as db:
        run = db.get(AgentRun, run_id)
        row = db.get(SandboxWorkspace, run_id)
        if generate_program:
            assert row is None, "The generation path must start without a staged workspace."
        else:
            revision = sandbox.store.stage(run.user_id, run.id, files)
            if row:
                row.revision = revision
            else:
                db.add(SandboxWorkspace(run_id=run_id, user_id=run.user_id, revision=revision))
        db.commit()
    program_arguments = {"files": source_files, "command": ["python", "analysis.py"]}
    replies = [plan_events(contract["required_criteria"])]
    if generate_program:
        replies.append(tool_events({"id": "generate-program", "name": "run_python", "arguments": program_arguments}))
    replies.append(text_events("The source-bound result is ready for the approved checks."))
    gateway = LedgerFixtureGateway(factory, replies)
    agent = AgentWorker(session_factory=factory, gateway_factory=lambda _db: gateway,
                        poll_seconds=0.02, lease_seconds=30)
    assert asyncio.run(drive(agent, sandbox))
    assert load(factory, run_id).pending_approval["kind"] == "plan"
    approve_owned(factory, run_id)
    assert asyncio.run(drive(agent, sandbox))
    pending = load(factory, run_id)
    if generate_program:
        assert pending.state == "waiting_approval", (pending.state, pending.error_code, pending.final_report)
        assert pending.pending_approval["action"]["name"] == "run_python"
        assert pending.pending_approval["action"]["arguments"] == program_arguments
        assert runner.calls == []
        with factory() as db:
            assert db.scalar(select(func.count()).select_from(SandboxJob).where(
                SandboxJob.run_id == run_id, SandboxJob.operation == "execute")) == 0
            row = db.get(SandboxWorkspace, run_id)
            # Automatic scratchpad initialization is the only permitted file
            # before the owner approves the proposed program and exact inputs.
            snapshot = sandbox.store.snapshot(pending.user_id, run_id, row.revision if row else None)
            assert set(snapshot) <= {"NOTES.md"}
        approve_owned(factory, run_id)
        assert asyncio.run(drive(agent, sandbox))
        pending = load(factory, run_id)
    assert pending.state == "waiting_approval", (pending.state, pending.error_code, pending.final_report)
    assert pending.pending_approval["action"]["name"] == "run_tests"
    assert pending.pending_approval["action"]["arguments"]["review"] is True
    assert len(runner.calls) == int(generate_program)
    approve_owned(factory, run_id)
    assert asyncio.run(drive(agent, sandbox))
    return gateway, runner


def persisted_contract(factory):
    source = contract_arguments()
    document_id = add_document(factory, text=source["paper"]["passage"])
    with factory() as db:
        document = db.get(Document, document_id)
        passage = db.scalar(select(DocumentChunk).where(DocumentChunk.document_id == document_id))
        source["paper"].update(document_id=document_id, filename=document.filename, sha256=document.sha256,
            passage_id=passage.id, page=passage.page_number, passage=passage.content,
            passage_sha256=contracts.text_hash(passage.content))
    return contracts.build_contract(**source)


@pytest.mark.parametrize(("corrupt_metric", "generate_program"), [(False, False), (True, False), (False, True)])
def test_actual_agent_worker_resolves_frozen_source_and_requires_bound_sandbox_evidence(database, tmp_path,
                                                                                       corrupt_metric, generate_program):
    contract = persisted_contract(database)
    tool_names = ["workspace_read", "workspace_list", "run_tests"] + (["run_python"] if generate_program else [])
    run_id = new_run(database, project_id="owned-project", profile_id="reproduction-fixture",
        acceptance_criteria=contract["required_criteria"], tool_allowlist=tool_names,
        bounds={"max_steps": 160, "max_tool_calls_per_tool": 24, "max_output_tokens": 4096, "max_repairs": 0})
    with database() as db:
        run = db.get(AgentRun, run_id)
        run.flags = {**run.flags, "tainted": True, "reproduction": contract}
        db.commit()
    gateway, runner = complete_reproduction_fixture(database, tmp_path / "workspace", run_id, contract,
        corrupt_metric=corrupt_metric, generate_program=generate_program)
    run = load(database, run_id)
    assert run.state == ("failed" if corrupt_metric else "succeeded")
    assert run.final_report["verification"]["status"] == ("failed" if corrupt_metric else "verified")
    with database() as db:
        proof = list(db.scalars(select(AgentVerification).where(AgentVerification.run_id == run_id)
                               .order_by(AgentVerification.criterion_index)))
        assert [row.verifier for row in proof] == [item["verifier"] for item in contract["required_criteria"]]
        assert [row.status for row in proof] == ["pass", "fail" if corrupt_metric else "pass", "pass", "pass"]
        jobs = list(db.scalars(select(SandboxJob).where(SandboxJob.run_id == run_id,
                                                       SandboxJob.operation == "execute")))
        assert len(jobs) == 1 + int(generate_program) and all(job.user_id == "owner-one" for job in jobs)
        review = next(job for job in jobs if job.specification.get("check_mode") == "review")
        assert review.result["checks"]["tests"]["passed"] == 3
        if generate_program:
            execution = next(job for job in jobs if job.specification.get("check_mode") is None)
            assert execution.specification["command"] == ["python", "analysis.py"]
            assert execution.specification["files"] == {**contract["seed_files"], "analysis.py": ANALYSIS_FIXTURE.read_text()}
            assert [item["path"] for item in execution.result["changed_files"]] == ["result.json"]
        assert run_view(db, db.get(AgentRun, run_id))["final_report"] == run.final_report
        assert replay_run(db, "owner-one", run_id)["report"] == run.final_report
        assert db.scalar(select(func.count()).select_from(UsageEntry).where(UsageEntry.run_id == run_id)) == 2 + int(generate_program)
    assert len(gateway.calls) == 2 + int(generate_program) and len(runner.calls) == 1 + int(generate_program)
    assert contract["inputs"]["csv_text"] not in json.dumps(run.acceptance_criteria)


@pytest.mark.parametrize("has_contract", [False, True])
def test_worker_rejects_forged_numeric_reference_without_queueing_a_job(database, has_contract):
    contract = example_contract()
    criterion = copy.deepcopy(next(item for item in contract["required_criteria"] if item["verifier"] == "numeric_check"))
    criterion["arguments"]["source_binding"]["sha256"] = "0" * 64
    run_id = new_run(database, acceptance_criteria=[criterion], bounds={"max_repairs": 0})
    with database() as db:
        run = db.get(AgentRun, run_id)
        run.checkpoint = {**run.checkpoint, "phase": "verify", "candidate": "Untrusted claimed answer.",
                          "verification_index": 0, "repairs": 0, "criteria_hash": content_hash([criterion])}
        if has_contract:
            run.flags = {**run.flags, "reproduction": contract}
        db.commit()
    gateway = ScriptedGateway([])
    agent = AgentWorker(session_factory=database, gateway_factory=lambda _db: gateway, poll_seconds=0.02)
    assert asyncio.run(agent.process_one())
    run = load(database, run_id)
    assert run.final_report["verification"]["status"] == "unverified"
    with database() as db:
        proof = db.scalar(select(AgentVerification).where(AgentVerification.run_id == run_id))
        assert proof.code == "invalid_verifier_arguments" and proof.status == "inconclusive"
        assert db.scalar(select(func.count()).select_from(SandboxJob)) == 0
    assert gateway.calls == []
