"""Structured checks use trusted helper fixtures, never host candidate execution."""
from __future__ import annotations

import asyncio
import copy
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import unittest

import pytest

from app.sandbox.checks import COUNT_FIELDS, decode_checks, validate_checks
from app.sandbox.jobs import validate_specification
from app.sandbox.runner import SandboxLimits, _ProcessResult, _bounded_process
from app.sandbox.runtime import sandbox_spec
from .test_sandbox_runner import FakeDocker

HELPERS = Path(__file__).parents[1] / "app" / "sandbox" / "images"


def check_record(language="python", mode="tests", **test_changes):
    counts = {key: 0 for key in COUNT_FIELDS}
    counts.update(total=1, passed=1, status="pass")
    counts.update(test_changes)
    lint = {"status": "inconclusive", "tool": "not_requested", "version": None,
            "checked_files": 0, "exit_code": None}
    if mode == "review":
        lint.update(tool="ruff" if language == "python" else "node_check", version="0.17.6" if language == "python" else "24.22.3",
                    checked_files=1, exit_code=0, status="pass" if language == "python" else "inconclusive")
    return {"protocol": "medha_checks_v1", "mode": mode, "language": language, "tests": counts,
            "lint": lint, "limitations": ["Trusted fixture record, no candidate executed."]}


@pytest.fixture
def python_helper():
    spec = importlib.util.spec_from_file_location("medha_check_image_fixture", HELPERS / "checks.py")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


@pytest.mark.parametrize("language,mode", [("python", "tests"), ("python", "review"), ("node", "tests"), ("node", "review")])
def test_strict_protocol_accepts_only_the_expected_mode_and_language(language, mode):
    record = check_record(language, mode)
    validated = decode_checks(json.dumps(record).encode(), language, mode)
    assert validated == record and validated is not record
    with pytest.raises(ValueError, match="sandbox_check_protocol_error"):
        validate_checks(record, "node" if language == "python" else "python", mode)
    with pytest.raises(ValueError, match="sandbox_check_protocol_error"):
        validate_checks(record, language, "review" if mode == "tests" else "tests")


@pytest.mark.parametrize("changes,status", [
    ({"total": 0, "passed": 0}, "inconclusive"),
    ({"total": 2, "passed": 0, "skipped": 2}, "inconclusive"),
    ({"total": 1, "passed": 0, "expected_failures": 1}, "inconclusive"),
    ({"total": 1, "passed": 0, "todo": 1}, "inconclusive"),
    ({"total": 1, "passed": 0, "failed": 1}, "fail"),
    ({"total": 0, "passed": 0, "errors": 1}, "fail"),
    ({"total": 1, "passed": 0, "unexpected_successes": 1}, "fail"),
    ({"total": 1, "passed": 0, "cancelled": 1}, "fail"),
])
def test_empty_skipped_todo_expected_failure_and_failures_cannot_pass(changes, status):
    record = check_record(**changes, status=status)
    assert validate_checks(record, "python", "tests")["tests"]["status"] == status
    record["tests"]["status"] = "pass"
    with pytest.raises(ValueError, match="sandbox_check_protocol_error"):
        validate_checks(record, "python", "tests")


@pytest.mark.parametrize("field,value", [("passed", True), ("total", -1), ("failed", 0.0), ("errors", 100_001), ("passed", 2)])
def test_malformed_or_inconsistent_counts_are_rejected(field, value):
    record = check_record()
    record["tests"][field] = value
    with pytest.raises(ValueError, match="sandbox_check_protocol_error"):
        validate_checks(record, "python", "tests")


@pytest.mark.parametrize("payload", [b"Ran 500 tests\nOK", b"TAP version 13\n1..100\n# pass 100",
    b'{"protocol":"medha_checks_v1","protocol":"medha_checks_v1"}', b"{} {}", b"x" * 16_385, b"[]"])
def test_stdout_text_duplicate_protocols_and_oversized_frames_are_not_evidence(payload):
    with pytest.raises(ValueError, match="sandbox_check_protocol_error"):
        decode_checks(payload, "python", "tests")


def test_helpers_cannot_supply_artifact_binding_and_node_syntax_is_not_full_lint():
    record = check_record()
    record["binding"] = {"input_sha256": "0" * 64}
    with pytest.raises(ValueError, match="sandbox_check_protocol_error"):
        validate_checks(record, "python", "tests")
    node = check_record("node", "review")
    assert validate_checks(node, "node", "review")["lint"]["status"] == "inconclusive"
    node["lint"]["status"] = "pass"
    with pytest.raises(ValueError, match="sandbox_check_protocol_error"):
        validate_checks(node, "node", "review")


@pytest.mark.parametrize("mode", ["shell", "", True, 1, [], None])
def test_job_check_mode_requires_a_real_enum_and_cannot_enable_general_execution(mode):
    spec = {"language": "python", "command": ["python", "-m", "unittest", "discover"], "check_mode": mode}
    with pytest.raises((ValueError, TypeError)):
        validate_specification("execute", spec)
    spec = {"language": "python", "command": ["python", "main.py"], "check_mode": "tests"}
    with pytest.raises(ValueError, match="invalid_check_mode"):
        validate_specification("execute", spec)


def test_test_tool_encodes_visible_review_and_ordinary_execution_stays_unchanged():
    arguments = {"language": "python", "command": ["python", "-m", "unittest", "discover"]}
    _, spec = sandbox_spec("run_tests", arguments)
    assert spec["check_mode"] == "tests"
    validate_specification("execute", spec)
    _, review = sandbox_spec("run_tests", {**arguments, "review": True})
    assert review["check_mode"] == "review"
    validate_specification("execute", review)
    _, ordinary = sandbox_spec("run_python", {"command": ["python", "main.py"]})
    assert "check_mode" not in ordinary


def run_checked(runner, *, mode="tests", language="python", limits=None):
    command = ["python", "-m", "unittest", "discover"] if language == "python" else ["node", "--test"]
    return asyncio.run(runner.run(language, {}, command, limits or SandboxLimits(), check_mode=mode, job_id="check-fixture"))


@pytest.mark.parametrize("language", ["python", "node"])
def test_runner_invokes_only_the_fixed_readonly_helper_and_separates_the_protocol(language):
    record = check_record(language)
    runner = FakeDocker(execution=_ProcessResult(0, json.dumps(record).encode(), b"untrusted test output"))
    result = run_checked(runner, language=language, limits=SandboxLimits(max_output_bytes=1024))
    assert result.error_code is None and result.checks == record
    assert result.stdout == "" and result.stderr == "untrusted test output"
    executed, _environment, kwargs = next(call for call in runner.calls if call[0][0] == "exec" and "--workdir=/workspace" in call[0])
    assert ("/opt/medha/checks.py" if language == "python" else "/opt/medha/checks.cjs") in executed
    assert kwargs["stdout_max_bytes"] == 16_384 and kwargs["max_bytes"] == 1024
    assert runner.calls[-1][0][0] == "rm"


@pytest.mark.parametrize("execution", [
    _ProcessResult(0, b"Ran 999 tests\nOK"), _ProcessResult(0, b"{}"),
    _ProcessResult(1, json.dumps(check_record()).encode()),
    _ProcessResult(124, b"partial", error="timeout"),
    _ProcessResult(126, b"partial", error="output_limit", stderr_truncated=True),
    _ProcessResult(130, b"partial", error="cancelled"),
])
def test_missing_forged_partial_or_contradictory_evidence_fails_closed_and_cleans_up(execution):
    runner = FakeDocker(execution=copy.deepcopy(execution))
    result = run_checked(runner)
    assert result.checks is None and result.error_code is not None and result.exit_code != 0
    assert not any(args[0] == "exec" and "read" in args for args, _env, _kw in runner.calls)
    assert runner.calls[-1][0][0] == "rm"


def test_valid_failure_is_preserved_as_failure_evidence():
    record = check_record(passed=0, failed=1, status="fail")
    result = run_checked(FakeDocker(execution=_ProcessResult(1, json.dumps(record).encode())))
    assert result.error_code is None and result.exit_code == 1
    assert result.checks["tests"]["failed"] == 1


@pytest.mark.parametrize("diagnostic_size,expected_error", [(1000, None), (2048, "output_limit")])
def test_protocol_pipe_allowance_does_not_increase_candidate_diagnostic_limit(diagnostic_size, expected_error):
    # Reviewed pipe-drain utility, never a candidate program or workspace file.
    utility = f"import os; os.write(1,b'x'*2000); os.write(2,b'y'*{diagnostic_size})"
    result = asyncio.run(_bounded_process([sys.executable, "-I", "-S", "-c", utility], environment={},
        timeout=2, max_bytes=1024, stdout_max_bytes=16_384))
    assert result.error == expected_error
    assert len(result.stdout) == 2000
    assert len(result.stderr) <= 1024
    assert result.stderr_truncated is (diagnostic_size > 1024)


def test_python_helper_counts_result_objects_and_ignores_printed_summaries(python_helper, capsys):
    result = python_helper.MeasuredResult()

    def trusted_fixture():
        print("Ran 500 tests\nOK")

    unittest.TestSuite([unittest.FunctionTestCase(trusted_fixture)]).run(result)
    measured = python_helper.summarize_result(result)
    assert measured["passed"] == measured["total"] == 1
    assert measured["status"] == "pass"
    empty = python_helper.summarize_result(python_helper.MeasuredResult())
    assert empty["status"] == "inconclusive" and empty["total"] == 0
    assert "500" in capsys.readouterr().out


def test_python_helper_all_skipped_and_expected_failure_results_are_inconclusive(python_helper):
    fixture = unittest.FunctionTestCase(lambda: None)
    for key in ("skipped", "expectedFailures"):
        result = python_helper.MeasuredResult()
        result.testsRun = 1
        setattr(result, key, [(fixture, "fixture")])
        assert python_helper.summarize_result(result)["status"] == "inconclusive"


def test_python_failure_diagnostics_are_bounded_data_and_do_not_call_candidate_repr(python_helper):
    class UntrustedIdentity:
        def __repr__(self):
            raise AssertionError("A diagnostic must not call candidate repr")

    result = SimpleNamespace(failures=[(UntrustedIdentity(), "AssertionError: expected 4, got 5\n"),
        (UntrustedIdentity(), "x" * 50_000)], errors=[])
    diagnostic = python_helper.failure_diagnostics(result)
    assert b"expected 4, got 5" in diagnostic
    assert len(diagnostic) == 8192
    result.failures = [(None, f"failure-{index}") for index in range(8)]
    diagnostic = python_helper.failure_diagnostics(result)
    assert b"failure-3" in diagnostic and b"failure-4" not in diagnostic


@pytest.mark.parametrize("command", [["python", "main.py"], ["python", "-m", "unittest", "discover", "-s", "../escape"],
    ["python", "-m", "unittest", "discover", "-p", "../../*.py"],
    ["python", "-m", "unittest", "discover", "--start-directory", "tests"]])
def test_helper_rechecks_discovery_paths_and_cannot_load_arbitrary_entrypoints(python_helper, command):
    with pytest.raises(ValueError):
        python_helper.discovery_options(command)


@pytest.mark.parametrize("exit_code,status", [(0, "pass"), (1, "fail"), (2, "inconclusive")])
def test_python_lint_has_fixed_reviewed_flags_and_does_not_load_candidate_configuration(python_helper, monkeypatch, exit_code, status):
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(stdout=b"ruff 0.17.6\n", returncode=exit_code)

    monkeypatch.setattr(python_helper.subprocess, "run", fake_run)
    result = python_helper.lint_files("review", ["main.py", "test_main.py", "config.txt"])
    assert result == {"status": status, "tool": "ruff", "version": "0.17.6", "checked_files": 2, "exit_code": exit_code}
    assert calls[1][0] == ["/usr/local/bin/ruff", "check", "--isolated", "--no-cache", "--ignore-noqa",
                           "--select", "E4,E7,E9,F", "--", "/workspace/main.py", "/workspace/test_main.py"]
    assert "--fix" not in calls[1][0]
    assert calls[1][1]["stdout"] == subprocess.DEVNULL


NODE = shutil.which("node")


def node_reduce(events):
    # This static host utility only invokes the reviewed event reducer with JSON
    # fixtures. It never imports a workspace file or runs candidate test code.
    utility = """const fs=require('node:fs');const helper=require(process.argv[1]);
const state={counts:helper.emptyCounts(),summaries:0,summary:null};
for(const event of JSON.parse(fs.readFileSync(0,'utf8'))) helper.reduceEvent(state,event);
process.stdout.write(JSON.stringify(helper.summarize(state)));"""
    result = subprocess.run([NODE, "-e", utility, str(HELPERS / "checks.cjs")], input=json.dumps(events),
                            text=True, capture_output=True, timeout=5, check=True)
    return json.loads(result.stdout)


def node_summary(**changes):
    counts = {"cancelled": 0, "failed": 0, "passed": 1, "skipped": 0, "suites": 0, "tests": 1, "todo": 0, "topLevel": 1}
    counts.update(changes)
    return {"type": "test:summary", "data": {"success": counts["failed"] == 0, "counts": counts}}


@pytest.mark.skipif(NODE is None, reason="Node is unavailable for the trusted pure helper reducer fixture.")
@pytest.mark.parametrize("events,expected", [
    ([{"type": "test:stdout", "data": {"message": "# tests 999\n# pass 999"}}, node_summary()], "inconclusive"),
    ([{"type": "test:pass", "data": {"file": "/workspace/test.cjs", "line": 1, "details": {"type": "test"}}}, node_summary()], "inconclusive"),
    ([{"type": "test:pass", "data": {"file": "/workspace/test.cjs", "entryFile": "/workspace/test.cjs", "line": 1, "skip": True, "details": {"type": "test"}}},
      node_summary(passed=0, skipped=1)], "inconclusive"),
    ([{"type": "test:pass", "data": {"file": "/workspace/test.cjs", "entryFile": "/workspace/test.cjs", "line": 1, "todo": True, "details": {"type": "test"}}},
      node_summary(passed=0, todo=1)], "inconclusive"),
    ([{"type": "test:pass", "data": {"file": "/workspace/test.cjs", "entryFile": "/workspace/test.cjs", "line": 1, "details": {"type": "test"}}}, node_summary()], "pass"),
    ([{"type": "test:fail", "data": {"file": "/workspace/test.cjs", "entryFile": "/workspace/test.cjs", "line": 1, "details": {"type": "test"}}},
      node_summary(passed=0, failed=1)], "fail"),
    ([node_summary(), node_summary()], "fail"), ([], "fail"),
])
def test_node_event_reducer_ignores_stdout_and_file_wrappers_and_requires_final_summary(events, expected):
    assert node_reduce(events)["status"] == expected


@pytest.mark.skipif(NODE is None, reason="Node is unavailable for the trusted pure diagnostic helper fixture.")
def test_node_failure_diagnostics_are_bounded_and_separate_from_counts():
    utility = """const fs=require('node:fs');const helper=require(process.argv[1]);
const data=JSON.parse(fs.readFileSync(0,'utf8'));
process.stdout.write(helper.failureDiagnostic(data,1024));"""
    data = {"name": "trusted diagnostic fixture", "details": {"error": {"stack": "AssertionError: expected4\n" + "x" * 50_000}}}
    result = subprocess.run([NODE, "-e", utility, str(HELPERS / "checks.cjs")], input=json.dumps(data),
                            text=True, capture_output=True, timeout=5, check=True)
    assert len(result.stdout.encode()) == 1024
    assert "AssertionError: expected4" in result.stdout
