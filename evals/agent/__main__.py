"""Run offline harness checks or explicitly authorized real-model evaluations."""
from __future__ import annotations

import argparse
import asyncio
from decimal import Decimal
import json
from pathlib import Path
import sys
import tempfile


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--mode", choices=("deterministic", "real"), default="deterministic")
    result.add_argument("--task", action="append", default=[], help="Task ID; repeat to select a subset.")
    result.add_argument("--list", action="store_true", help="List public task IDs and categories without executing anything.")
    result.add_argument("--output", type=Path, help="Write the measured JSON report to this new file.")
    result.add_argument("--workspace-root", type=Path, help="Keep isolated fixture databases/workspaces here for inspection.")
    result.add_argument("--allow-live", action="store_true", help="Explicitly authorize calls to the configured model provider.")
    result.add_argument("--profile", help="An existing enabled gateway profile; never a model/provider default.")
    result.add_argument("--user-id", help="The existing consenting owner whose real allowance and ledger are used.")
    result.add_argument("--interactive-approvals", action="store_true",
                        help="Review exact plans/tool actions in this terminal. Without it, approvals remain pending.")
    result.add_argument("--per-task-tokens", type=int, default=50_000)
    result.add_argument("--per-task-cost-usd", type=Decimal, default=Decimal("1"))
    result.add_argument("--suite-tokens", type=int, default=200_000)
    result.add_argument("--suite-cost-usd", type=Decimal, default=Decimal("5"))
    return result


async def _approval(task, run, *, interactive, input_fn=input):
    if not interactive:
        return False
    pending = run.get("pending_approval")
    if not isinstance(pending, dict):
        return False
    display = {"task_id": task.id, "state": run.get("state"), "proposal": pending}
    if pending.get("kind") == "plan":
        # Scoring criteria remain fixed across models, and are approved visibly.
        display["evaluation_acceptance_criteria"] = task.criteria
    print(json.dumps(display, ensure_ascii=True, sort_keys=True, default=str))
    try:
        answer = await asyncio.to_thread(input_fn, "Type APPROVE for this exact proposal, or Enter to leave it pending: ")
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip() == "APPROVE"


async def _execute(args, tasks, *, root, suite_runner, bridge_factory=None, input_fn=input):
    options = {"root": root, "mode": args.mode}
    if args.mode == "real":
        from app.core.config import settings
        from app.sandbox.runner import DockerRunner
        from evals.agent.live import LiveGatewayBridge
        bridge = (bridge_factory or LiveGatewayBridge)(args.user_id, args.profile,
            allow_live=args.allow_live, max_tokens=args.per_task_tokens,
            max_cost_usd=args.per_task_cost_usd, suite_max_tokens=args.suite_tokens,
            suite_max_cost_usd=args.suite_cost_usd)
        options.update(gateway_builder=bridge.factory, usage_loader=bridge.usage_loader,
                       profile_rows=bridge.profile_rows, profile_id=bridge.profile_id,
                       runner_factory=lambda _task: DockerRunner(docker_host=settings.sandbox_docker_host),
                       approval_handler=lambda task, run: _approval(task, run,
                           interactive=args.interactive_approvals, input_fn=input_fn))
    return await suite_runner(tasks=tasks, **options)


def main(argv=None, *, suite_runner=None, bridge_factory=None, input_fn=input):
    arguments = parser()
    args = arguments.parse_args(argv)
    # The repository's documented PYTHONPATH=backend works for CLI and CI. Do
    # not import application modules for --help or silently change credentials.
    from evals.agent.corpus import TASKS
    selected = [task for task in TASKS if not args.task or task.id in args.task]
    missing = set(args.task) - {task.id for task in selected}
    if missing:
        arguments.error("Unknown task ID; use --list to inspect available tasks.")
    if args.list:
        print(json.dumps([{"id": task.id, "category": task.category} for task in selected], sort_keys=True))
        return 0
    if args.output is None:
        arguments.error("--output is required for an executed evaluation.")
    if args.output.exists():
        arguments.error("The output file already exists; choose a new report path.")
    if args.mode == "real" and (not args.allow_live or not args.profile or not args.user_id):
        arguments.error("Real evaluation requires --allow-live, --profile, and --user-id.")
    if args.mode == "deterministic" and (args.allow_live or args.profile or args.user_id or args.interactive_approvals):
        arguments.error("Live-provider and owner-approval options require --mode real.")
    if args.interactive_approvals and input_fn is input and not sys.stdin.isatty():
        arguments.error("Interactive approval requires an attached terminal; omit it to report pending approvals.")
    if suite_runner is None:
        from evals.agent.runner import run_suite
        suite_runner = run_suite
    try:
        if args.workspace_root:
            args.workspace_root.mkdir(parents=True, exist_ok=False)
            report = asyncio.run(_execute(args, selected, root=args.workspace_root,
                suite_runner=suite_runner, bridge_factory=bridge_factory, input_fn=input_fn))
        else:
            with tempfile.TemporaryDirectory(prefix="medha-agent-eval-") as directory:
                report = asyncio.run(_execute(args, selected, root=Path(directory),
                    suite_runner=suite_runner, bridge_factory=bridge_factory, input_fn=input_fn))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as destination:
            json.dump(report, destination, ensure_ascii=True, indent=2, sort_keys=True, allow_nan=False)
            destination.write("\n")
        summary = report["summary"]
        print(json.dumps({"mode": args.mode, "output": str(args.output), "summary": summary}, sort_keys=True))
        if summary.get("failed", 0) or summary.get("verified_label_violations", 0):
            return 1
        return 2 if summary.get("pending", 0) else 0
    except KeyboardInterrupt:
        print("Evaluation interrupted. No completed-suite result was claimed.")
        return 130
    except Exception:
        # Database URLs, provider responses and credentials never belong on this
        # CLI's error path. Detailed source observations stay in owned records.
        print("Evaluation could not complete. Check flags, owner/profile, budgets, worker availability, and report paths.")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
