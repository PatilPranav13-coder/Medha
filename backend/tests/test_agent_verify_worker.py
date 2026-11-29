"""Real verifier orchestration with scripted models and a queued fake sandbox.

Candidate programs never execute on the test host. Sandbox success fixtures are
measurements supplied by a fake runner through the actual worker publication path.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import pytest
from app.agent import worker as worker_module
from app.agent.models import AgentRun
from app.agent.replay import replay_run
from app.agent.runtime import PreparedAction, ToolRuntime
from app.agent.service import content_hash, run_view
from app.agent.tools import builtins, registry
from app.agent.tools.policy import configure_allowance
from app.agent.verify import engine, offline
from app.agent.verify.models import AgentVerification
from app.agent.worker import AgentWorker
from app.gateway.models import ModelProfile
from app.gateway.types import GatewayEvent
from app.models import DocumentChunk, Project
from app.sandbox import jobs as sandbox_jobs
from app.sandbox import worker as sandbox_worker
from app.sandbox.checks import COUNT_FIELDS
from app.sandbox.models import SandboxJob, SandboxWorkspace
from app.sandbox.runner import SandboxResult
from app.sandbox.worker import SandboxWorker
from sqlalchemy import func, select, update

from .test_agent_context_retrieval import add_document
from .test_agent_queue import isolated_agent_database, new_run
from .test_agent_worker import ScriptedGateway, approve, load, plan_and_approve, plan_events, steps, text_events

SCHEMA = {"description": "Return the integer value 2.", "verifier": "schema_check", "arguments": {
    "schema": {"type": "object", "properties": {"value": {"type": "integer", "const": 2}},
               "required": ["value"], "additionalProperties": False}}}
MODEL = {"description": "Identify unsupported claims in the candidate.",
         "verifier": "consistency_check", "arguments": {}}
TESTS = {"description": "Execute at least one registered sandbox test.", "verifier": "tests_pass",
         "arguments": {"language": "python", "command": ["python", "-m", "unittest", "discover"], "minimum_tests": 1}}
CITATIONS = {"description": "Every citation resolves to an owned exact quotation.", "verifier": "citation_check",
             "arguments": {"text_pointer": "/text", "citations_pointer": "/citations", "minimum_citations": 1}}
CANDIDATE = '{"value": 2}'


@pytest.fixture
def database(tmp_path, monkeypatch):
    for module in (worker_module, registry, builtins, sandbox_jobs, sandbox_worker):
        monkeypatch.setattr(module, "settings", replace(module.settings, agent_enabled=True, sandbox_enabled=True))
    with isolated_agent_database(tmp_path) as factory:
        yield factory


def worker(factory, gateway, tools=None):
    # This intentionally uses the production default verification_runner.
    return AgentWorker(session_factory=factory, gateway_factory=lambda _db: gateway, tools=tools,
                       poll_seconds=0.02, lease_seconds=30)


def records(factory, run_id):
    with factory() as db:
        return list(db.scalars(select(AgentVerification).where(AgentVerification.run_id == run_id)
                              .order_by(AgentVerification.round_index, AgentVerification.criterion_index)))


def execute(factory, criteria, replies, *, bounds=None, tools=None, **run_options):
    run_id = new_run(factory, bounds=bounds or {}, **run_options)
    gateway = ScriptedGateway([plan_events(criteria), *replies])
    agent = worker(factory, gateway, tools)
    plan_and_approve(factory, agent, run_id)
    assert asyncio.run(agent.process_one())
    return run_id, gateway, agent


def test_default_verification_persists_evidence_before_reporting_verified(database):
    run_id, gateway, _ = execute(database, [SCHEMA], [text_events(CANDIDATE)])
    run = load(database, run_id)
    assert run.state == "succeeded"
    assert run.final_report["text"] == CANDIDATE
    assert run.final_report["verification"]["status"] == "verified"
    saved = records(database, run_id)
    assert len(saved) == 1 and saved[0].status == "pass"
    assert saved[0].candidate_hash == content_hash(CANDIDATE)
    assert saved[0].id == run.final_report["verification"]["checks"][0]["id"]
    assert len(gateway.calls) == 2


@pytest.mark.parametrize("max_repairs", [0, 2])
def test_schema_failures_exhaust_exactly_the_approved_repair_bound(database, max_repairs):
    invalid = '{"value": 9}'
    run_id, gateway, _ = execute(database, [SCHEMA], [text_events(invalid)] * (max_repairs + 1),
                                 bounds={"max_repairs": max_repairs})
    run = load(database, run_id)
    assert run.state == "failed" and run.error_code == "verification_failed"
    assert run.final_report["verification"]["status"] == "failed"
    assert run.final_report["text"] == invalid
    saved = records(database, run_id)
    assert [row.round_index for row in saved] == list(range(max_repairs + 1))
    assert all(row.status == "fail" for row in saved)
    assert len(gateway.calls) == max_repairs + 2
    assert run.checkpoint["repairs"] == max_repairs


def test_repair_feedback_is_untrusted_and_replay_uses_no_verifier_or_model(database, monkeypatch):
    run_id, gateway, _ = execute(database, [SCHEMA], [text_events('{"value": 9}'), text_events(CANDIDATE)])
    run = load(database, run_id)
    assert run.state == "succeeded" and run.final_report["verification"]["status"] == "verified"
    saved = records(database, run_id)
    assert [(row.round_index, row.status) for row in saved] == [(0, "fail"), (1, "pass")]
    assert [check["id"] for check in run.final_report["verification"]["checks"]] == [saved[1].id]
    assert run.flags["tainted"]
    feedback = next(message for message in gateway.calls[-1]["request"].messages
                    if "verification_failure" in str(message.get("content", "")))
    assert "<UNTRUSTED_TOOL_RESULT>" in feedback["content"]
    before = len(gateway.calls)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Replay must use only stored observations.")

    monkeypatch.setattr(offline, "schema_check", forbidden)
    with database() as db:
        replay = replay_run(db, "owner-one", run_id)
    assert replay["report"] == run.final_report
    assert replay["messages"] == run.checkpoint["messages"]
    assert len(gateway.calls) == before


def test_multiple_criteria_produce_distinct_proof_steps_and_complete_summary(database):
    second = {**SCHEMA, "description": "Confirm that the result also meets the owner-reviewed duplicate constraint."}
    run_id, _, _ = execute(database, [SCHEMA, second], [text_events(CANDIDATE)])
    saved = records(database, run_id)
    assert len(saved) == 2 and len({record.step_id for record in saved}) == 2
    assert load(database, run_id).final_report["verification"]["status"] == "verified"


def test_a_passing_criterion_does_not_hide_an_inconclusive_required_review(database):
    run_id, gateway, _ = execute(database, [SCHEMA, MODEL], [text_events(CANDIDATE)])
    run = load(database, run_id)
    assert run.state == "succeeded" and run.final_report["verification"]["status"] == "unverified"
    assert [row.status for row in records(database, run_id)] == ["pass", "inconclusive"]
    assert records(database, run_id)[1].code == "independent_model_unavailable"
    assert len(gateway.calls) == 2


def test_tampered_earlier_proof_is_not_reported_as_verified_by_the_worker(database, monkeypatch):
    original = AgentWorker._complete

    def alter_first_record(agent, db, current, step_id, output, checkpoint):
        original(agent, db, current, step_id, output, checkpoint)
        if output.get("record_id") and checkpoint.get("verification_index") == 1:
            db.execute(update(AgentVerification).where(AgentVerification.id == output["record_id"])
                       .values(artifact_hash="a" * 64), execution_options={"synchronize_session": False})

    monkeypatch.setattr(AgentWorker, "_complete", alter_first_record)
    run_id, _, _ = execute(database, [SCHEMA, SCHEMA], [text_events(CANDIDATE)])
    run = load(database, run_id)
    assert run.state == "succeeded"
    assert run.final_report["verification"]["status"] == "unverified"
    assert len(run.final_report["verification"]["checks"]) == 1


@pytest.mark.parametrize("mutation", ["delete", "tamper"])
def test_public_report_and_replay_recheck_passing_records_after_completion(database, mutation):
    run_id, _, _ = execute(database, [SCHEMA], [text_events(CANDIDATE)])
    original = load(database, run_id).final_report
    assert original["verification"]["status"] == "verified"
    with database() as db:
        record = db.scalar(select(AgentVerification).where(AgentVerification.run_id == run_id))
        if mutation == "delete":
            db.delete(record)
        else:
            record.evidence = {"fabricated": "Changed after the verification transaction."}
        db.commit()
    with database() as db:
        current = db.get(AgentRun, run_id)
        public = run_view(db, current)
        assert public["final_report"]["verification"]["status"] == "unverified"
        assert current.final_report == original
        with pytest.raises(ValueError, match="replay_verification_integrity_error"):
            replay_run(db, "owner-one", run_id)
    assert load(database, run_id).final_report == original


@pytest.mark.parametrize("case", ["missing", "foreign", "quote", "valid"])
def test_research_citations_are_checked_against_owned_passages_in_the_worker(database, case):
    with database() as db:
        db.add_all([Project(id="owned-project", user_id="owner-one", name="Owned"),
                    Project(id="foreign-project", user_id="owner-two", name="Foreign")])
        db.commit()
    owned_document = add_document(database, text="Evidence records a measured value of 2.")
    foreign_document = add_document(database, user_id="owner-two", project_id="foreign-project",
                                    text="Evidence records a measured value of 2.")
    with database() as db:
        owned = db.scalar(select(DocumentChunk.id).where(DocumentChunk.document_id == owned_document))
        foreign = db.scalar(select(DocumentChunk.id).where(DocumentChunk.document_id == foreign_document))
    passage_id = "fabricated-passage" if case == "missing" else foreign if case == "foreign" else owned
    quote = "An invented result." if case == "quote" else "a measured value of 2"
    candidate = json.dumps({"text": f'"{quote}" [cite:{passage_id}]',
        "citations": [{"passage_id": passage_id, "quote": quote}]})
    run_id, _, _ = execute(database, [CITATIONS], [text_events(candidate)], bounds={"max_repairs": 0},
                             project_id="owned-project")
    result = load(database, run_id)
    assert result.state == ("succeeded" if case == "valid" else "failed")
    assert result.final_report["verification"]["status"] == ("verified" if case == "valid" else "failed")
    assert records(database, run_id)[0].status == ("pass" if case == "valid" else "fail")


def profiles(factory):
    with factory() as db:
        db.add_all([ModelProfile(id=name, provider="openai_compat", model=name, base_url="http://provider.invalid/v1",
            tier="cheap", context_window=window, max_output_tokens=1024, enabled=True)
            for name, window in (("primary", 32768), ("review-requested", 65536), ("review-fallback", 32768))])
        db.commit()


def profiled_events(text, profile_id="primary", reason="stop"):
    return [GatewayEvent("text_delta", {"text": text}),
            GatewayEvent("stop", {"reason": reason, "profile_id": profile_id})]


@pytest.mark.parametrize("case,expected_code,expected_state,expected_verification", [
    ("requested", "model_review_passed", "succeeded", "verified"),
    ("fallback", "model_review_passed", "succeeded", "verified"),
    ("primary", "review_model_not_independent", "succeeded", "unverified"),
    ("missing_id", "review_model_not_independent", "succeeded", "unverified"),
    ("unknown_id", "review_model_not_independent", "succeeded", "unverified"),
    ("malformed", "invalid_model_review", "succeeded", "unverified"),
    ("tool_call", "invalid_model_review", "succeeded", "unverified"),
    ("incomplete", "invalid_model_review", "succeeded", "unverified"),
    ("unsupported", "unsupported_claims", "failed", "failed"),
])
def test_model_review_records_actual_identity_and_rejects_invalid_or_dependent_reviews(
    database, case, expected_code, expected_state, expected_verification,
):
    profiles(database)
    actual = {"fallback": "review-fallback", "primary": "primary", "missing_id": None,
              "unknown_id": "not-an-allowed-profile"}.get(case, "review-requested")
    content = json.dumps({"unsupported_claims": ["The result is unsupported."] if case == "unsupported" else [],
                          "limitations": []})
    review = profiled_events("not valid JSON" if case == "malformed" else content, actual,
                            "length" if case == "incomplete" else "stop")
    if case == "tool_call":
        review.insert(0, GatewayEvent("tool_call", {"id": "forbidden", "name": "run_tests", "arguments": {}}))
    run_id, gateway, _ = execute(database, [SCHEMA, MODEL], [profiled_events(CANDIDATE), review],
                                 bounds={"max_repairs": 0}, profile_id="primary")
    run = load(database, run_id)
    assert run.state == expected_state
    assert run.final_report["verification"]["status"] == expected_verification
    saved = records(database, run_id)
    assert saved[1].code == expected_code and saved[1].assurance == "model_review"
    if case in {"requested", "fallback"}:
        assert saved[1].evidence["profile_id"] == actual
    assert gateway.calls[-1]["policy"]["profile_id"] == "review-requested"
    assert gateway.calls[-1]["policy"]["tier"] == "cheap"
    assert gateway.calls[-1]["policy"]["task_type"] == "verification"
    assert gateway.calls[-1]["request"].tools == []
    assert any("UNTRUSTED_TOOL_RESULT" in str(message.get("content", ""))
               for message in gateway.calls[-1]["request"].messages)


def test_model_review_alone_remains_unverified_in_the_final_worker_report(database):
    profiles(database)
    review = profiled_events('{"unsupported_claims": [], "limitations": []}', "review-requested")
    run_id, _, _ = execute(database, [MODEL], [profiled_events(CANDIDATE), review], profile_id="primary")
    run = load(database, run_id)
    assert run.state == "succeeded" and run.final_report["verification"]["status"] == "unverified"
    assert records(database, run_id)[0].status == "pass"


def test_review_never_calls_a_model_with_an_omitted_part_of_the_candidate(database, monkeypatch):
    profiles(database)
    with database() as db:
        for name in ("review-requested", "review-fallback"):
            db.get(ModelProfile, name).context_window = 4096
        db.commit()
    assemblies = []

    class ObservedAssembler(engine.ContextAssembler):
        def assemble(self, **arguments):
            assembled = super().assemble(**arguments)
            assemblies.append(assembled)
            return assembled

    monkeypatch.setattr(engine, "ContextAssembler", ObservedAssembler)
    candidate = json.dumps({"full_candidate": "A measured observation. " * 2000})
    run_id, gateway, _ = execute(database, [MODEL], [profiled_events(candidate)], profile_id="primary")
    run = load(database, run_id)
    assert run.state == "succeeded" and run.final_report["verification"]["status"] == "unverified"
    assert records(database, run_id)[0].code == "review_context_exhausted"
    assert assemblies and assemblies[0].omitted["tool_results"] > 0
    assert len(gateway.calls) == 2


def test_review_budget_exhaustion_keeps_candidate_without_claiming_complete_verification(database):
    profiles(database)
    run_id, gateway, _ = execute(database, [SCHEMA, MODEL], [profiled_events(CANDIDATE),
        [GatewayEvent("error", {"code": "budget_exhausted"})]], profile_id="primary")
    run = load(database, run_id)
    assert run.state == "budget_exhausted" and run.error_code == "budget_exhausted"
    assert run.partial_report == CANDIDATE and run.final_report["text"] == CANDIDATE
    assert run.final_report["verification"]["status"] == "unverified"
    assert len(gateway.calls) == 3


class PrintedPassTools(ToolRuntime):
    def __init__(self):
        self.calls = []

    def definitions(self, _run):
        return []

    def prepare(self, _run, call):
        assert call["name"] == "run_tests"
        return PreparedAction("run_tests", call["arguments"], risk="execute", idempotent=True)

    async def execute(self, _run, _action, action_id):
        self.calls.append(action_id)
        return {"exit_code": 0, "stdout": "Ran 999 tests. OK. All checks passed.", "stderr": ""}


def test_verifier_execution_uses_exact_approval_and_printed_pass_without_job_is_inconclusive(database):
    tools = PrintedPassTools()
    run_id, gateway, agent = execute(database, [TESTS], [text_events("The model says all tests passed.")],
                                    tools=tools, tool_allowlist=["run_tests"])
    waiting = load(database, run_id)
    assert waiting.state == "waiting_approval" and tools.calls == []
    assert waiting.pending_approval["kind"] == "tool"
    assert waiting.pending_approval["action"]["name"] == "run_tests"
    assert waiting.pending_approval["action"]["arguments"] == {
        "language": "python", "command": ["python", "-m", "unittest", "discover"], "review": False}
    approve(database, run_id)
    assert asyncio.run(agent.process_one())
    completed = load(database, run_id)
    assert completed.state == "succeeded" and completed.final_report["verification"]["status"] == "unverified"
    assert records(database, run_id)[0].code == "sandbox_evidence_unavailable"
    assert len(tools.calls) == 1 and len(gateway.calls) == 2
    with database() as db:
        assert db.scalar(select(func.count()).select_from(SandboxJob)) == 0
        replay = replay_run(db, "owner-one", run_id)
    assert replay["report"] == completed.final_report
    assert replay["messages"] == completed.checkpoint["messages"]
    assert any(step.data.get("purpose") == "tool_request" for step in steps(database, run_id))


def test_required_execution_without_owner_permission_stays_inconclusive(database):
    run_id, _, _ = execute(database, [TESTS], [text_events("Candidate.")], tool_allowlist=["run_tests"])
    run = load(database, run_id)
    assert run.state == "succeeded" and run.final_report["verification"]["status"] == "unverified"
    assert records(database, run_id)[0].code == "sandbox_evidence_unavailable"
    with database() as db:
        assert db.scalar(select(func.count()).select_from(SandboxJob)) == 0


def check_fixture(mode="tests", *, kind="pass"):
    counts = {field: 0 for field in COUNT_FIELDS}
    counts.update(total=1, passed=1, status="pass")
    if kind == "fail":
        counts.update(passed=0, failed=1, status="fail")
    elif kind == "skipped":
        counts.update(passed=0, skipped=1, status="inconclusive")
    lint = {"status": "inconclusive", "tool": "not_requested", "version": None,
            "checked_files": 0, "exit_code": None}
    if mode == "review":
        lint = {"status": "pass", "tool": "ruff", "version": "0.17.6", "checked_files": 1, "exit_code": 0}
    return {"protocol": "medha_checks_v1", "mode": mode, "language": "python", "tests": counts,
            "lint": lint, "limitations": ["Deterministic fake runner fixture; no host candidate execution."]}


class MeasurementRunner:
    def __init__(self, kind="pass"):
        self.kind = kind
        self.calls = []

    async def run(self, language, files, command, limits, **options):
        self.calls.append({"language": language, "files": files, "command": command, "options": options})
        mode = options.get("check_mode")
        assert mode in {"tests", "review"}
        kind = self.kind.removesuffix("_truncated")
        return SandboxResult(exit_code=1 if kind == "fail" else 0, stdout="Fixture runner output.",
            checks=check_fixture(mode, kind=kind), stdout_truncated=self.kind.endswith("_truncated"),
            changed_files={"changed.txt": "The test changed its subject."} if self.kind == "changed" else {})

    async def cancel(self, _job_id):
        return None


async def drive(agent, sandbox):
    async def work():
        running = asyncio.create_task(agent.process_one())
        try:
            while not running.done():
                await sandbox.process_one()
                await asyncio.sleep(0.005)
            return await running
        finally:
            if not running.done():
                running.cancel()
                try:
                    await running
                except asyncio.CancelledError:
                    pass

    return await asyncio.wait_for(work(), timeout=10)


def grant(factory, *, reading=False):
    names = ["run_tests", "workspace_read", "workspace_list"] if reading else ["run_tests"]
    permissions = ["sandbox:execute", "workspace:read"] if reading else ["sandbox:execute"]
    with factory() as db:
        configure_allowance(db, "owner-one", names, permissions)
        db.commit()


@pytest.mark.parametrize("kind,status,state,code", [
    ("pass", "verified", "succeeded", "sandbox_checks_passed"),
    ("fail", "failed", "failed", "tests_failed"),
    ("fail_truncated", "failed", "failed", "tests_failed"),
    ("pass_truncated", "unverified", "succeeded", "incomplete_test_execution"),
    ("skipped", "unverified", "succeeded", "insufficient_executed_tests"),
    ("changed", "failed", "failed", "check_changed_workspace"),
])
def test_owned_queued_sandbox_measurements_are_required_for_test_verification(
    database, tmp_path, kind, status, state, code,
):
    grant(database)
    runner = MeasurementRunner(kind)
    sandbox = SandboxWorker(database, runner=runner, storage_root=tmp_path / "workspace", poll_seconds=0.02)
    run_id = new_run(database, tool_allowlist=["run_tests"], preapproved_tools=["run_tests"], bounds={"max_repairs": 0})
    gateway = ScriptedGateway([plan_events([TESTS]), text_events("Candidate awaiting execution evidence.")])
    agent = worker(database, gateway)
    plan_and_approve(database, agent, run_id)
    assert asyncio.run(drive(agent, sandbox))
    run = load(database, run_id)
    assert run.state == state and run.final_report["verification"]["status"] == status
    saved = records(database, run_id)
    assert saved[0].code == code
    assert len(runner.calls) == 1 and runner.calls[0]["options"]["check_mode"] == "tests"
    with database() as db:
        job = db.scalar(select(SandboxJob).where(SandboxJob.run_id == run_id))
        assert job.user_id == "owner-one" and job.state == "succeeded"
        assert job.specification_hash == content_hash({"operation": job.operation, "specification": job.specification})
        assert saved[0].evidence["job_id"] == job.id
        assert job.result["checks"]["binding"]["output_sha256"] == db.get(SandboxWorkspace, run_id).revision
        replay = replay_run(db, "owner-one", run_id)
    assert replay["report"] == run.final_report


@pytest.mark.parametrize("kind", ["pass", "changed"])
def test_code_review_uses_bound_workspace_reads_and_preserves_measured_execution_failures(database, tmp_path, kind):
    grant(database, reading=True)
    runner = MeasurementRunner(kind)
    sandbox = SandboxWorker(database, runner=runner, storage_root=tmp_path / "review-workspace", poll_seconds=0.02)
    criterion = {"description": "Review the declared source and execute tests.", "verifier": "code_review_check",
        "arguments": {"language": "python", "paths": ["answer.py"],
                      "tests": {"command": ["python", "-m", "unittest", "discover"], "minimum_tests": 1}}}
    run_id = new_run(database, tool_allowlist=["run_tests", "workspace_read", "workspace_list"],
                     preapproved_tools=["run_tests"],
                     bounds={"max_repairs": 0})
    revision = sandbox.store.stage("owner-one", run_id, {"answer.py": "value = 2\n"})
    with database() as db:
        db.add(SandboxWorkspace(run_id=run_id, user_id="owner-one", revision=revision))
        db.commit()
    gateway = ScriptedGateway([plan_events([criterion]), text_events("The declared source is ready for review.")])
    agent = worker(database, gateway)
    plan_and_approve(database, agent, run_id)
    assert asyncio.run(drive(agent, sandbox))
    pending = load(database, run_id)
    assert pending.state == "waiting_approval" and pending.flags["tainted"]
    assert pending.pending_approval["action"]["name"] == "run_tests"
    assert pending.pending_approval["action"]["arguments"]["review"] is True
    assert runner.calls == []
    approve(database, run_id)
    assert asyncio.run(drive(agent, sandbox))
    run = load(database, run_id)
    assert run.state == ("failed" if kind == "changed" else "succeeded")
    assert run.final_report["verification"]["status"] == ("failed" if kind == "changed" else "verified")
    saved = records(database, run_id)[0]
    if kind == "changed":
        assert saved.code == "check_changed_workspace"
    else:
        assert saved.evidence["source_scan"]["files"][0]["path"] == "answer.py"
        assert saved.evidence["lint"]["tool"] == "ruff"
    with database() as db:
        jobs = list(db.scalars(select(SandboxJob).where(SandboxJob.run_id == run_id)))
        assert sorted(job.operation for job in jobs) == ["execute", "workspace_list", "workspace_read"]
        replay = replay_run(db, "owner-one", run_id)
    assert replay["report"] == run.final_report
    assert len(gateway.calls) == 2
