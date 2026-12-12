"""Evaluation CLI consent and output boundaries; no provider or Docker calls."""
from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from decimal import Decimal
from itertools import product
from types import SimpleNamespace

import pytest
from app.core import config
from app.sandbox.runner import DockerRunner

from evals.agent import __main__ as cli
from evals.agent.corpus import CORPUS_VERSION, TASKS
from evals.agent.fakes import FixtureRunner


def forbidden(*_args, **_kwargs):
    pytest.fail("This CLI boundary must not invoke execution, input, or provider setup.")


def report(*, mode="deterministic", passed=1, failed=0, pending=0, violations=0):
    return {
        "mode": mode,
        "fixture_revision": CORPUS_VERSION,
        "tasks": [],
        "summary": {
            "total": passed + failed + pending,
            "passed": passed,
            "failed": failed,
            "pending": pending,
            "verified_label_violations": violations,
        },
    }


def real_options():
    return ["--mode", "real", "--allow-live", "--profile", "owner-profile", "--user-id", "owner-one"]


class BridgeProbe:
    """Only records configuration; neither method opens a database or network."""

    def __init__(self):
        self.calls = []
        self.profile_id = "owner-profile"
        self.profile_rows = [{"id": self.profile_id, "model": "fixture-model"}]

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self

    def factory(self, *_args, **_kwargs):
        forbidden()

    def usage_loader(self, *_args, **_kwargs):
        forbidden()


def test_list_is_read_only_and_exposes_only_public_metadata(tmp_path, capsys):
    output = tmp_path / "unused-report.json"
    workspace = tmp_path / "unused-workspace"
    code = cli.main(
        ["--list", "--output", str(output), "--workspace-root", str(workspace)],
        suite_runner=forbidden,
        bridge_factory=forbidden,
        input_fn=forbidden,
    )
    assert code == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed == [{"id": task.id, "category": task.category} for task in TASKS]
    assert len(listed) == 26
    assert all(set(row) == {"id", "category"} for row in listed)
    assert not output.exists()
    assert not workspace.exists()


def test_list_filters_in_corpus_order_without_exposing_private_task_fields(capsys):
    code = cli.main(
        ["--list", "--task", TASKS[-1].id, "--task", TASKS[0].id, "--task", TASKS[0].id],
        suite_runner=forbidden,
        bridge_factory=forbidden,
    )
    assert code == 0
    assert json.loads(capsys.readouterr().out) == [
        {"id": task.id, "category": task.category} for task in (TASKS[0], TASKS[-1])
    ]


def test_unknown_task_rejected_before_any_execution(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["--task", "not-a-task", "--output", str(tmp_path / "out.json")],
                 suite_runner=forbidden, bridge_factory=forbidden)
    assert error.value.code == 2
    assert "Unknown task ID" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_executed_evaluation_requires_an_explicit_report_path(capsys):
    with pytest.raises(SystemExit) as error:
        cli.main([], suite_runner=forbidden, bridge_factory=forbidden)
    assert error.value.code == 2
    assert "--output is required" in capsys.readouterr().err


@pytest.mark.parametrize("live,profile,owner", [
    values for values in product((False, True), repeat=3) if not all(values)
])
def test_real_mode_requires_all_three_consent_and_identity_inputs(tmp_path, capsys, live, profile, owner):
    args = ["--mode", "real", "--output", str(tmp_path / "out.json")]
    if live:
        args.append("--allow-live")
    if profile:
        args.extend(["--profile", "owner-profile"])
    if owner:
        args.extend(["--user-id", "owner-one"])
    with pytest.raises(SystemExit) as error:
        cli.main(args, suite_runner=forbidden, bridge_factory=forbidden)
    assert error.value.code == 2
    assert "requires --allow-live, --profile, and --user-id" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("options", [
    ["--allow-live"], ["--profile", "owner-profile"], ["--user-id", "owner-one"],
    ["--interactive-approvals"],
    ["--allow-live", "--profile", "owner-profile", "--user-id", "owner-one"],
])
def test_default_deterministic_mode_rejects_live_options(tmp_path, capsys, options):
    with pytest.raises(SystemExit) as error:
        cli.main(["--output", str(tmp_path / "out.json"), *options],
                 suite_runner=forbidden, bridge_factory=forbidden)
    assert error.value.code == 2
    assert "require --mode real" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_real_interactive_input_requires_a_terminal_before_provider_setup(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cli.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    with pytest.raises(SystemExit) as error:
        cli.main([*real_options(), "--interactive-approvals", "--output", str(tmp_path / "out.json")],
                 suite_runner=forbidden, bridge_factory=forbidden)
    assert error.value.code == 2
    assert "requires an attached terminal" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_deterministic_dispatch_has_no_live_bridge_or_approval_hooks(tmp_path, capsys):
    output = tmp_path / "out.json"
    workspace = tmp_path / "workspace"
    observed = []
    expected = report(passed=2)

    async def suite_runner(**options):
        observed.append(options)
        assert set(options) == {"tasks", "root", "mode"}
        assert options["tasks"] == [TASKS[0], TASKS[-1]]
        assert options["root"] == workspace
        assert workspace.is_dir()
        assert options["mode"] == "deterministic"
        return expected

    code = cli.main(
        ["--output", str(output), "--workspace-root", str(workspace),
         "--task", TASKS[-1].id, "--task", TASKS[0].id],
        suite_runner=suite_runner, bridge_factory=forbidden, input_fn=forbidden,
    )
    assert code == 0
    assert len(observed) == 1
    assert json.loads(output.read_text()) == expected
    assert json.loads(capsys.readouterr().out)["summary"] == expected["summary"]


def test_real_dispatch_passes_exact_owner_budgets_and_actual_docker_runner(tmp_path, capsys, monkeypatch):
    bridge = BridgeProbe()
    output = tmp_path / "out.json"
    observed = []
    expected = report(mode="real", passed=0, pending=1)
    monkeypatch.setattr(config, "settings", replace(config.settings, sandbox_docker_host="unix:///tmp/eval-docker.sock"))
    monkeypatch.setattr(DockerRunner, "_call", forbidden)

    async def suite_runner(**options):
        observed.append(options)
        assert set(options) == {
            "tasks", "root", "mode", "gateway_builder", "usage_loader", "profile_rows",
            "profile_id", "runner_factory", "approval_handler",
        }
        assert options["tasks"] == [TASKS[0]]
        assert options["mode"] == "real"
        assert options["root"].is_dir()
        assert options["gateway_builder"] == bridge.factory
        assert options["usage_loader"] == bridge.usage_loader
        assert options["profile_rows"] is bridge.profile_rows
        assert options["profile_id"] == "owner-profile"
        runner = options["runner_factory"](TASKS[0])
        assert type(runner) is DockerRunner
        assert not isinstance(runner, FixtureRunner)
        assert runner.docker_host == "unix:///tmp/eval-docker.sock"
        assert await options["approval_handler"](TASKS[0], {
            "state": "waiting_approval",
            "pending_approval": {"kind": "plan", "approval_hash": "a" * 64, "action": {"goal": "Reviewed goal"}},
        }) is False
        return expected

    code = cli.main([
        *real_options(), "--output", str(output), "--task", TASKS[0].id,
        "--per-task-tokens", "12000", "--per-task-cost-usd", "0.45",
        "--suite-tokens", "50000", "--suite-cost-usd", "1.25",
    ], suite_runner=suite_runner, bridge_factory=bridge, input_fn=forbidden)
    assert code == 2
    assert len(observed) == 1
    assert bridge.calls == [(("owner-one", "owner-profile"), {
        "allow_live": True,
        "max_tokens": 12000,
        "max_cost_usd": Decimal("0.45"),
        "suite_max_tokens": 50000,
        "suite_max_cost_usd": Decimal("1.25"),
    })]
    assert not observed[0]["root"].exists()
    assert json.loads(output.read_text()) == expected
    emitted = json.loads(capsys.readouterr().out)
    assert emitted["summary"]["pending"] == 1
    assert emitted["summary"]["passed"] == 0


@pytest.mark.parametrize("answer,allowed", [
    ("APPROVE", True), (" APPROVE\n", True), ("approve", False), ("", False),
    ("YES", False), ("APPROVE everything", False), ("APPROVED", False),
])
def test_interactive_approval_requires_the_explicit_word_and_displays_exact_proposal(capsys, answer, allowed):
    pending = {
        "kind": "plan", "approval_hash": "a" * 64,
        "action": {"goal": "Proposed goal", "acceptance_criteria": [{"description": "Review this exact plan"}]},
    }
    prompts = []

    def input_fn(prompt):
        prompts.append(prompt)
        return answer

    result = asyncio.run(cli._approval(TASKS[0], {
        "state": "waiting_approval", "pending_approval": pending,
    }, interactive=True, input_fn=input_fn))
    assert result is allowed
    assert len(prompts) == 1
    assert "Type APPROVE for this exact proposal" in prompts[0]
    assert json.loads(capsys.readouterr().out) == {
        "task_id": TASKS[0].id, "state": "waiting_approval", "proposal": pending,
        "evaluation_acceptance_criteria": list(TASKS[0].criteria),
    }


def test_tool_approval_displays_exact_action_without_substituting_a_plan(capsys):
    pending = {
        "kind": "tool", "approval_hash": "b" * 64,
        "action": {"name": "run_python", "arguments": {"command": ["python", "solution.py"]}},
    }
    result = asyncio.run(cli._approval(TASKS[0], {
        "state": "waiting_approval", "pending_approval": pending,
    }, interactive=True, input_fn=lambda _prompt: "APPROVE"))
    assert result is True
    assert json.loads(capsys.readouterr().out) == {
        "task_id": TASKS[0].id, "state": "waiting_approval", "proposal": pending,
    }


@pytest.mark.parametrize("answer,expected", [("APPROVE", 0), ("", 2), (EOFError, 2)])
def test_real_interactive_cli_uses_injected_input_without_implicit_approval(tmp_path, capsys, answer, expected):
    output = tmp_path / "report.json"
    bridge = BridgeProbe()
    proposals = []

    def input_fn(prompt):
        proposals.append(prompt)
        if answer is EOFError:
            raise EOFError()
        return answer

    async def suite_runner(**options):
        approved = await options["approval_handler"](TASKS[0], {
            "state": "waiting_approval",
            "pending_approval": {"kind": "plan", "approval_hash": "d" * 64, "action": {"goal": "Review me"}},
        })
        return report(mode="real", passed=int(approved), pending=int(not approved))

    code = cli.main([*real_options(), "--interactive-approvals", "--output", str(output)],
                    suite_runner=suite_runner, bridge_factory=bridge, input_fn=input_fn)
    assert code == expected
    assert len(proposals) == 1
    assert len(bridge.calls) == 1
    captured = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert captured[0]["proposal"]["approval_hash"] == "d" * 64
    assert captured[1]["summary"]["pending"] == int(expected == 2)
    assert json.loads(output.read_text())["summary"] == captured[1]["summary"]


@pytest.mark.parametrize("interruption", [EOFError, KeyboardInterrupt])
def test_interrupted_approval_stays_pending(capsys, interruption):
    def input_fn(_prompt):
        raise interruption()

    assert asyncio.run(cli._approval(TASKS[0], {
        "state": "waiting_approval",
        "pending_approval": {"kind": "tool", "approval_hash": "c" * 64, "action": {}},
    }, interactive=True, input_fn=input_fn)) is False
    assert json.loads(capsys.readouterr().out)["proposal"]["approval_hash"] == "c" * 64


@pytest.mark.parametrize("pending", [None, "not-a-proposal", []])
def test_no_approval_input_is_requested_without_a_pending_proposal(capsys, pending):
    assert asyncio.run(cli._approval(TASKS[0], {"pending_approval": pending},
                                    interactive=True, input_fn=forbidden)) is False
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("failed,pending,violations,expected", [
    (0, 0, 0, 0), (0, 1, 0, 2), (1, 0, 0, 1), (0, 0, 1, 1),
    (1, 1, 0, 1), (0, 1, 1, 1),
])
def test_report_summary_drives_exit_code_and_preserves_measured_counts(tmp_path, capsys, failed, pending,
                                                                   violations, expected):
    output = tmp_path / "report.json"
    measured = report(passed=2, failed=failed, pending=pending, violations=violations)

    async def suite_runner(**_options):
        return measured

    assert cli.main(["--output", str(output)], suite_runner=suite_runner, bridge_factory=forbidden) == expected
    assert json.loads(output.read_text()) == measured
    assert json.loads(capsys.readouterr().out)["summary"] == measured["summary"]


def test_existing_report_is_never_overwritten_or_executed(tmp_path, capsys):
    output = tmp_path / "report.json"
    original = '{"owner_report":"preserve these bytes"}\n'
    output.write_text(original)
    with pytest.raises(SystemExit) as error:
        cli.main(["--output", str(output)], suite_runner=forbidden, bridge_factory=forbidden)
    assert error.value.code == 2
    assert "output file already exists" in capsys.readouterr().err
    assert output.read_text() == original


def test_report_created_during_execution_is_preserved_by_exclusive_open(tmp_path, capsys):
    output = tmp_path / "report.json"
    original = "Another process created this report.\n"

    async def suite_runner(**_options):
        output.write_text(original)
        return report()

    assert cli.main(["--output", str(output)], suite_runner=suite_runner, bridge_factory=forbidden) == 2
    assert output.read_text() == original
    text = capsys.readouterr().out
    assert "could not complete" in text
    assert '"passed"' not in text


@pytest.mark.parametrize("source", ["bridge", "runner"])
def test_exception_details_never_leak_to_cli_or_report(tmp_path, capsys, caplog, source):
    output = tmp_path / "report.json"
    private_detail = "private-provider-database-detail-must-not-be-printed"
    bridge = BridgeProbe()

    def failing_bridge(*_args, **_kwargs):
        raise RuntimeError(private_detail)

    async def failing_runner(**_options):
        raise RuntimeError(private_detail)

    code = cli.main([*real_options(), "--output", str(output)],
                    suite_runner=forbidden if source == "bridge" else failing_runner,
                    bridge_factory=failing_bridge if source == "bridge" else bridge)
    assert code == 2
    captured = capsys.readouterr()
    assert "Evaluation could not complete" in captured.out
    assert private_detail not in captured.out + captured.err + caplog.text
    assert not output.exists()


def test_interrupt_does_not_claim_a_completed_suite(tmp_path, capsys):
    output = tmp_path / "report.json"

    async def interrupted_runner(**_options):
        raise KeyboardInterrupt()

    assert cli.main(["--output", str(output)], suite_runner=interrupted_runner, bridge_factory=forbidden) == 130
    assert "No completed-suite result was claimed" in capsys.readouterr().out
    assert not output.exists()
