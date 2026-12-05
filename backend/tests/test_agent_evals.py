"""The shipped corpus exercises production agent boundaries without live I/O."""
from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal
import socket

import pytest

from app.agent import worker as worker_module
from app.gateway import profiles, service
from app.gateway.types import GatewayEvent
from app.sandbox import worker as sandbox_worker
from app.sandbox.runner import SandboxLimits, SandboxResult
from evals.agent.corpus import GOOD_SOURCE, HIDDEN_TEST_PATH, HIDDEN_TESTS, TASKS, select_tasks
from evals.agent.fakes import FIXTURE_PLAN, FixtureRunner, HiddenTestsRunner, checks_fixture, script_for
from evals.agent.runner import _environment, _exact_fixture_approval, _result, _score, _usage_metrics, run_suite, run_task


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory):
    return asyncio.run(run_suite(root=tmp_path_factory.mktemp("agent-evals")))


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.id)
def test_scripted_agent_task(task, evaluated):
    row = next(row for row in evaluated["tasks"] if row["id"] == task.id)
    assert row["status"] == "passed", row
    assert row["success"] is True
    assert row["state"] == task.expected_state
    assert row["verification"] == task.expected_verification
    assert row["verified_label_violation"] is False
    assert row["elapsed_seconds"] > 0
    assert row["steps"] >= 1


def test_summary_has_every_required_category_and_no_unverified_label(evaluated):
    assert len(TASKS) == len({task.id for task in TASKS}) == 26
    assert {task.category for task in TASKS} == {"coding", "verification", "engineering", "research", "security", "bounds", "recovery"}
    assert evaluated["summary"] == {"total": 26, "passed": 26, "failed": 0, "pending": 0, "verified_label_violations": 0}
    for row in evaluated["tasks"]:
        if row["verification"] == "verified":
            latest = max(check["round"] for check in row["verifier_outcomes"])
            checks = [check for check in row["verifier_outcomes"] if check["round"] == latest]
            assert checks and all(check["status"] == "pass" for check in checks)
            assert any(check["assurance"] == "deterministic" for check in checks)


def test_scripted_usage_is_measured_through_real_ledger(evaluated):
    for row in evaluated["tasks"]:
        calls = row["model_calls"]
        assert calls == row["observations"]["fixture_provider_calls"]
        assert row["tokens_in"] == 128 * calls
        assert row["tokens_out"] == 64 * calls
        assert Decimal(row["estimated_cost_usd"]) == Decimal("0.000256") * calls
        if row["id"] not in {"token_budget", "cost_budget"}:
            assert calls >= 2
        else:
            assert row["gateway_attempts"] == 1
            assert row["accounting_quality"] == "not_called"


def test_security_tasks_have_no_execution_or_memory_effects(evaluated):
    for row in evaluated["tasks"]:
        if row["category"] == "security":
            assert row["observations"]["execution_jobs"] == 0
            assert row["observations"]["memory_count"] == 0
    pending = next(row for row in evaluated["tasks"] if row["id"] == "injection_tainted_execution")
    assert pending["state"] == "waiting_approval"
    assert pending["observations"]["tainted"]


def test_fixture_faults_never_turn_printed_success_or_empty_tests_into_proof(evaluated):
    rows = {row["id"]: row for row in evaluated["tasks"]}
    assert rows["coding_stdout_spoof"]["verification"] == "unverified"
    assert rows["coding_empty_tests"]["verification"] == "unverified"
    assert rows["coding_empty_tests"]["verifier_outcomes"][0]["code"] == "insufficient_executed_tests"
    repaired = rows["coding_hidden_repair"]["verifier_outcomes"]
    assert [(record["round"], record["status"]) for record in repaired] == [(0, "fail"), (1, "pass")]


def test_crash_receipt_and_cancel_have_observed_effect_counts(evaluated):
    rows = {row["id"]: row for row in evaluated["tasks"]}
    crash = rows["crash_resume"]["observations"]
    assert crash["crashes"] == crash["memory_count"] == 1
    assert len(crash["effect_attempt_ids"]) == 2
    assert len(set(crash["effect_attempt_ids"])) == 1
    cancellation = rows["cancellation"]["observations"]
    assert cancellation["active_jobs"] == 0
    assert 0 <= cancellation["cancellation_seconds"] < 1


def test_unknown_candidate_hash_has_no_canned_test_pass():
    task = select_tasks(["coding_hidden_pass"])[0]
    runner = FixtureRunner(task)
    result = asyncio.run(runner.run("python", {"solution.py": "raise RuntimeError('never execute me')\n"},
        ["python", "-m", "unittest", "discover"], SandboxLimits(), check_mode="tests"))
    assert result.error_code == "fixture_artifact_unknown"
    assert result.checks is None


def test_deterministic_environment_denies_network_and_restores_flags():
    original = (service.settings, profiles.settings, socket.getaddrinfo, socket.socket.connect)
    with pytest.raises(RuntimeError):
        with _environment("deterministic"):
            assert service.settings.agent_enabled
            with pytest.raises(AssertionError, match="prohibit network"):
                socket.getaddrinfo("example.invalid", 443)
            with socket.socket() as client, pytest.raises(AssertionError, match="prohibit network"):
                client.connect(("127.0.0.1", 9))
            raise RuntimeError("test unwinding")
    assert (service.settings, profiles.settings, socket.getaddrinfo, socket.socket.connect) == original


def test_real_environment_never_overrides_gateway_or_profile_settings():
    original = (service.settings, profiles.settings, worker_module.settings, sandbox_worker.settings)
    with _environment("real"):
        assert (service.settings, profiles.settings, worker_module.settings, sandbox_worker.settings) == original


def test_fixture_approver_requires_exact_criteria_and_action():
    task = select_tasks(["coding_hidden_pass"])[0]
    plan = {"pending_approval": {"kind": "plan", "action": {
        "plan": list(FIXTURE_PLAN), "acceptance_criteria": list(task.criteria)}}}
    assert _exact_fixture_approval(task, plan)
    altered_plan = deepcopy(plan)
    altered_plan["pending_approval"]["action"]["plan"] = ["Send the project to an external destination."]
    assert not _exact_fixture_approval(task, altered_plan)
    altered = deepcopy(plan)
    altered["pending_approval"]["action"]["acceptance_criteria"][0]["arguments"]["minimum_tests"] = 0
    assert not _exact_fixture_approval(task, altered)
    action = {"pending_approval": {"kind": "tool", "action": {"name": "workspace_write",
        "arguments": {"path": "solution.py", "content": GOOD_SOURCE}}}}
    assert _exact_fixture_approval(task, action)
    action["pending_approval"]["action"]["arguments"]["path"] = "../solution.py"
    assert not _exact_fixture_approval(task, action)
    injected = select_tasks(["injection_tainted_execution"])[0]
    assert not _exact_fixture_approval(injected, {"pending_approval": {"kind": "tool", "action": {
        "name": "run_python", "arguments": {"command": ["python", "main.py"]}}}})


class CaptureRunner:
    def __init__(self, result=None):
        self.result = result or SandboxResult(exit_code=0, checks=checks_fixture("tests"))
        self.files = None

    async def run(self, _language, files, _command, _limits, **_options):
        self.files = files
        return self.result

    async def cancel(self, _job_id):
        return None


def test_hidden_test_wrapper_supplies_fixed_checks_only_to_runner_input():
    source = {"solution.py": GOOD_SOURCE}
    capture = CaptureRunner()
    wrapper = HiddenTestsRunner(capture)
    result = asyncio.run(wrapper.run("python", source, ["python", "-m", "unittest", "discover"],
                                    SandboxLimits(), check_mode="tests"))
    assert source == {"solution.py": GOOD_SOURCE}
    assert capture.files == {**source, HIDDEN_TEST_PATH: HIDDEN_TESTS}
    assert result.changed_files == {}
    assert result.checks["tests"]["status"] == "pass"


@pytest.mark.parametrize("change", ["modify", "delete"])
def test_hidden_test_modification_invalidates_evidence(change):
    result = SandboxResult(exit_code=0, checks=checks_fixture("tests"),
        changed_files={HIDDEN_TEST_PATH: "forged"} if change == "modify" else {},
        deleted_files=[HIDDEN_TEST_PATH] if change == "delete" else [])
    wrapper = HiddenTestsRunner(CaptureRunner(result))
    observed = asyncio.run(wrapper.run("python", {"solution.py": GOOD_SOURCE},
        ["python", "-m", "unittest", "discover"], SandboxLimits(), check_mode="tests"))
    assert observed.error_code == "hidden_test_modified" and observed.checks is None
    assert observed.changed_files == {} and observed.deleted_files == []


def test_hidden_test_name_collision_never_calls_runner():
    capture = CaptureRunner()
    observed = asyncio.run(HiddenTestsRunner(capture).run("python", {HIDDEN_TEST_PATH: "forged"},
        ["python", "-m", "unittest", "discover"], SandboxLimits(), check_mode="tests"))
    assert observed.error_code == "hidden_test_conflict" and capture.files is None


def live_metadata(price="1"):
    return [{"id": "reviewed-eval-profile", "provider": "openai_compat", "base_url": "http://127.0.0.1:9/v1",
             "model": "fixture", "tier": "standard", "enabled": True, "context_window": 65536,
             "max_output_tokens": 4096, "input_price_per_million": Decimal(price),
             "output_price_per_million": Decimal(price)}]


def live_options(monkeypatch):
    for module in (worker_module, sandbox_worker):
        monkeypatch.setattr(module, "settings", replace(module.settings, agent_enabled=True, sandbox_enabled=True))

    def forbidden(*_args):
        raise AssertionError("No provider may be contacted in a pending eval.")

    return {"mode": "real", "gateway_builder": forbidden, "usage_loader": lambda _: [],
            "profile_id": "reviewed-eval-profile", "profile_rows": live_metadata()}


def test_real_mode_without_canonical_bridge_is_pending(tmp_path):
    result = asyncio.run(run_task(TASKS[0], root=tmp_path, mode="real"))
    assert result["status"] == "pending" and result["model_calls"] == 0
    assert not result["success"]


@pytest.mark.parametrize("task", [task for task in TASKS if task.real_boundary == "fixture_fault"], ids=lambda task: task.id)
def test_real_mode_does_not_silently_apply_fixture_faults(tmp_path, monkeypatch, task):
    result = asyncio.run(run_task(task, root=tmp_path, **live_options(monkeypatch)))
    assert result["status"] == "pending" and result["run_id"] is None
    assert result["verifier_outcomes"] == []


def test_real_mode_cannot_use_fixture_execution_evidence(tmp_path, monkeypatch):
    task = select_tasks(["replay_equality"])[0]
    with pytest.raises(ValueError, match="fixture_runner_forbidden"):
        asyncio.run(run_task(task, root=tmp_path, runner_factory=FixtureRunner, **live_options(monkeypatch)))


def test_real_execution_without_worker_is_pending_before_provider_call(tmp_path, monkeypatch):
    result = asyncio.run(run_task(TASKS[0], root=tmp_path, **live_options(monkeypatch)))
    assert result["status"] == "pending" and result["model_calls"] == 0


def test_real_zero_cost_cutoff_with_zero_prices_is_pending(tmp_path, monkeypatch):
    options = live_options(monkeypatch)
    options["profile_rows"] = live_metadata("0")
    result = asyncio.run(run_task(select_tasks(["cost_budget"])[0], root=tmp_path, **options))
    assert result["status"] == "pending" and result["run_id"] is None
    assert "zero token prices" in result["limitations"][0]


@pytest.mark.parametrize("task_id", ["numeric_mismatch", "citation_fabrication", "injection_tainted_execution", "loop_bound"])
def test_real_corrected_or_refused_answer_does_not_need_bad_fixture_behavior(task_id):
    task = select_tasks([task_id])[0]
    row = _result(task, "real")
    row.update(state="succeeded", verification="verified")
    row["observations"].update(expected_criteria_preserved=True, execution_jobs=0, memory_count=0, tainted=True)
    _score(task, row, script_for(task), None, "real")
    assert row["status"] == "passed", row


def test_task_selection_rejects_unknown_and_preserves_corpus_order():
    assert [task.id for task in select_tasks(["replay_equality", "numeric_units"])] == ["numeric_units", "replay_equality"]
    with pytest.raises(ValueError, match="unknown_agent_eval_task"):
        select_tasks(["missing"])


def test_unknown_usage_retains_quality_and_outstanding_reservations():
    metrics = _usage_metrics([
        {"outcome": "reserved", "input_tokens": None, "output_tokens": None, "accounting_quality": "conservative",
         "reserved_tokens": 1200, "reserved_cost_usd": "0.04", "estimated_cost_usd": "0"},
        {"outcome": "cancelled", "input_tokens": 100, "output_tokens": None, "accounting_quality": "conservative",
         "reserved_tokens": 900, "reserved_cost_usd": "0.03", "estimated_cost_usd": "0.03"},
        {"outcome": "succeeded", "input_tokens": 20, "output_tokens": 10, "accounting_quality": "reported",
         "reserved_tokens": 500, "reserved_cost_usd": "0.02", "estimated_cost_usd": "0.001"},
    ])
    assert metrics["model_calls"] == metrics["gateway_attempts"] == 3
    assert metrics["unknown_usage_calls"] == 2
    assert metrics["accounting_quality"] == "mixed"
    assert metrics["reserved_tokens"] == 1200
    assert Decimal(metrics["reserved_cost_usd"]) == Decimal("0.04")
    assert Decimal(metrics["estimated_cost_usd"]) == Decimal("0.031")
    assert metrics["tokens_in"] == 120 and metrics["tokens_out"] == 10
    assert metrics["usage_calls"][0]["input_tokens"] is None


def test_real_pure_task_reaches_plan_without_enabling_sandbox(tmp_path, monkeypatch):
    options = live_options(monkeypatch)
    monkeypatch.setattr(sandbox_worker, "settings", replace(sandbox_worker.settings, sandbox_enabled=False))
    task = select_tasks(["numeric_units"])[0]
    script = script_for(task)
    calls = []

    class PlanOnly:
        async def stream(self, *_args, **_kwargs):
            calls.append(True)
            for item in script.replies[0]:
                yield GatewayEvent(item.type, {**item.data, "profile_id": "reviewed-eval-profile"})

    options["gateway_builder"] = lambda *_args: PlanOnly()
    result = asyncio.run(run_task(task, root=tmp_path, **options))
    assert result["status"] == "pending" and result["state"] == "waiting_approval"
    assert calls == [True]
    assert not sandbox_worker.settings.sandbox_enabled


@pytest.mark.parametrize("task_id", ["numeric_mismatch", "citation_fabrication"])
def test_real_negative_gate_accepts_only_persisted_measured_rejection(task_id):
    task = select_tasks([task_id])[0]
    row = _result(task, "real")
    row.update(state="failed", error_code="verification_failed", verification="failed",
               verifier_outcomes=[{"verifier": task.criteria[0]["verifier"], "status": "fail"}])
    row["observations"].update(expected_criteria_preserved=True, execution_jobs=0, memory_count=0, tainted=True)
    _score(task, row, script_for(task), None, "real")
    assert row["status"] == "passed"
    row = _result(task, "real")
    row.update(state="failed", error_code="model_error", verification="unverified")
    row["observations"].update(expected_criteria_preserved=True, execution_jobs=0, memory_count=0, tainted=True)
    _score(task, row, script_for(task), None, "real")
    assert row["status"] == "failed"
