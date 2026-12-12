from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from evals.capability import __main__ as cli
from evals.capability.bank import load_tasks


class CapabilityReleaseGateTests(unittest.TestCase):
    def test_release_gate_records_pass_and_flags_incomplete_runs(self):
        bar = json.loads(Path(__file__).with_name("bar.json").read_text(encoding="utf-8"))
        tasks = load_tasks()
        counts = {key: sum(task["category"] == key for task in tasks) for key in bar}
        for issue in (None, "below_bar", "missing_category", "task_error", "worker_lost", "duplicate",
                      "truncated", "stale_summary", "wrong_category"):
            with self.subTest(issue=issue), tempfile.TemporaryDirectory() as directory:
                out = Path(directory) / "run"
                report = {
                    "task_count": len(tasks),
                    "categories": {key: {"passed": count, "total": count, "rate": 1.0, "wilson_95": [0.2, 1.0]}
                                   for key, count in counts.items()},
                    "latency_seconds": {"p50": 0.1, "p95": 0.2},
                    "estimated_tokens_per_second_mean": 4,
                    "peak_rss_mb": None,
                    "results": [{"id": task["id"], "category": task["category"], "passed": True,
                                 "error_type": None, "checker_note": ""} for task in tasks],
                }
                if issue == "below_bar":
                    report["categories"]["safety_refusal"].update(passed=0, rate=0.0)
                    for row in report["results"]:
                        if row["category"] == "safety_refusal":
                            row["passed"] = False
                elif issue == "missing_category":
                    del report["categories"]["coding"]
                elif issue == "task_error":
                    report["results"][0]["error_type"] = "BrainError"
                elif issue == "worker_lost":
                    row = next(row for row in report["results"] if row["category"] == "coding")
                    row.update(passed=False, checker_note="Python worker unavailable: missing image")
                    report["categories"]["coding"].update(passed=39, rate=39 / 40)
                elif issue == "duplicate":
                    report["results"][1] = report["results"][0].copy()
                elif issue == "truncated":
                    report["results"].pop()
                    report["task_count"] -= 1
                elif issue == "stale_summary":
                    report["results"][0]["passed"] = False
                elif issue == "wrong_category":
                    report["results"][0]["category"] = "coding"
                with (patch.object(cli, "_worker_failures", return_value=[]),
                      patch.object(cli, "make_brain"),
                      patch.object(cli, "run_suite", return_value=report),
                      redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
                    result = cli.main(["--model", "fixture", "--out", str(out), "--release-gate"])

                metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
                self.assertEqual(result, 0 if issue is None else 1)
                self.assertEqual(metrics["provider"], "openai_compat")
                self.assertEqual(metrics["release_gate"]["passed"], issue is None)
                self.assertEqual(len(metrics["release_gate"]["failures"]), int(issue is not None))
                if issue == "worker_lost":
                    self.assertIn("worker", metrics["release_gate"]["failures"][0])

    def test_release_gate_requires_both_workers_before_loading_model(self):
        worker_failure = (False, "Pinned JavaScript image is unavailable")
        with (patch.object(cli, "run_python_tests", return_value=(True, "")),
              patch.object(cli, "run_javascript_tests", return_value=worker_failure),
              patch.object(cli, "make_brain") as make_brain, redirect_stderr(io.StringIO()) as stderr):
            self.assertEqual(cli.main(["--model", "fixture", "--out", "unused", "--release-gate"]), 2)
        make_brain.assert_not_called()
        self.assertIn(worker_failure[1], stderr.getvalue())

    def test_fixture_brain_cannot_be_used_as_release_evidence(self):
        with patch.object(cli, "_worker_failures") as workers, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                cli.main(["--brain", "stub", "--model", "fixture", "--out", "unused", "--release-gate"])
        self.assertEqual(error.exception.code, 2)
        workers.assert_not_called()
