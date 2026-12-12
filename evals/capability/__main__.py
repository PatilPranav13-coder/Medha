"""CLI: python -m evals.capability --brain openai_compat --model <tag> --out reports/<model>/"""
from __future__ import annotations

import argparse
import sys

from evals.capability.runner import make_brain, run_suite, write_report
from evals.capability.sandbox import run_javascript_tests, run_python_tests


def _worker_failures() -> list[str]:
    # Run a trivial known-answer case through each real worker, including Docker.
    python_ok, python_note = run_python_tests("def identity(value):\n    return value\n", "identity", [[7, 7]])
    node_ok, node_note = run_javascript_tests("function identity(value) { return value; }", "identity", [[7, 7]])
    return [note for ok, note in [(python_ok, python_note), (node_ok, node_note)] if not ok]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure Medha's capability suite against a configured brain.")
    parser.add_argument("--brain", choices=("openai_compat", "medha", "stub"), default="openai_compat")
    parser.add_argument("--model", required=True, help="Local model tag, or a label for the experimental model")
    parser.add_argument("--out", required=True, help="Output directory, for example reports/qwen3-8b/")
    parser.add_argument("--release-gate", action="store_true",
                        help="Require the served beta model, both Docker workers and all capability thresholds.")
    parser.add_argument("--provider-sampling-defaults", action="store_true",
                        help="Omit temperature and top_p on OpenAI-compatible requests.")
    args = parser.parse_args(argv)
    if args.provider_sampling_defaults and args.brain != "openai_compat":
        parser.error("--provider-sampling-defaults requires --brain openai_compat")
    if args.release_gate:
        if args.brain != "openai_compat":
            parser.error("--release-gate requires --brain openai_compat for the served beta model")
        failures = _worker_failures()
        if failures:
            for failure in failures:
                print(f"Capability gate blocked: {failure}", file=sys.stderr)
            return 2
    brain = make_brain(args.brain, args.model, send_sampling_parameters=not args.provider_sampling_defaults)
    brain.warmup()
    report = run_suite(brain)
    report["provider"] = args.brain
    write_report(args.model, args.out, report, release_gate=args.release_gate)
    for category, scores in report["categories"].items():
        print(f"{category}: {scores['passed']}/{scores['total']} ({scores['rate']:.1%})")
    print(f"Wrote measured report to {args.out}")
    if args.release_gate and not report["release_gate"]["passed"]:
        for failure in report["release_gate"]["failures"]:
            print(f"Capability gate failed: {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
