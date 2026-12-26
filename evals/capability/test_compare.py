from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from backend.medha_brain import OpenAICompatBrain, StubBrain
from evals.capability.bank import load_tasks
from evals.capability.compare import compare, main
from evals.capability.runner import benchmark_digest, run_suite


def _report(model, outcomes):
    tasks = load_tasks()
    rows = [
        {"id": t["id"], "category": t["category"], "passed": True, "error_type": None, "checker_note": "",
         "turns_answered": len(t.get("turns", [None]))}
        for t in tasks
    ]
    indices = {name: iter([r for r in rows if r["category"] == category])
               for name, category in (("code", "coding"), ("research", "knowledge_reasoning"))}
    for name, passed in outcomes:
        next(indices[name])["passed"] = passed
    categories = {}
    for name in {t["category"] for t in tasks}:
        scores = [r["passed"] for r in rows if r["category"] == name]
        categories[name] = {"passed": sum(scores), "total": len(scores), "rate": sum(scores) / len(scores)}
    return {
        "model": model, "provider": "openai_compat", "generation": {},
        "benchmark_sha256": benchmark_digest(tasks, {}, native=False), "categories": categories,
        "task_count": len(rows), "results": rows, "release_gate": {"passed": True, "failures": []},
    }


class PairedComparisonTests(unittest.TestCase):
    def test_pairs_by_id_and_counts_discordant_outcomes(self):
        candidate = _report("candidate", [("code", True)] * 8 + [("research", False), ("research", True)])
        baseline = _report("baseline", [("code", False)] * 8 + [("research", False), ("research", True)])
        baseline["results"].reverse()
        result = compare(candidate, baseline)
        self.assertEqual(result["overall"], {"wins": 8, "losses": 0, "ties": 202})
        self.assertEqual(result["one_sided_p_value"], 1 / 256)
        self.assertTrue(result["candidate_win_on_task_bank"])

    def test_requires_significance_no_observed_regression_and_an_absolute_pass(self):
        candidate = _report("candidate", [("code", True)] * 8 + [("research", False)])
        baseline = _report("baseline", [("code", False)] * 8 + [("research", True)])
        result = compare(candidate, baseline)
        self.assertLess(result["one_sided_p_value"], 0.05)
        self.assertEqual(result["observed_category_regressions"], ["knowledge_reasoning"])
        self.assertFalse(result["candidate_win_on_task_bank"])

        candidate = _report("candidate", [("code", True)] * 8)
        candidate["release_gate"]["passed"] = False
        self.assertFalse(compare(candidate, baseline)["candidate_win_on_task_bank"])
        few_wins = _report("candidate", [("code", True)] * 4)
        four_losses = _report("baseline", [("code", False)] * 4)
        self.assertFalse(compare(few_wins, four_losses)["candidate_win_on_task_bank"])

    def test_rejects_nonmatching_or_unscorable_reports(self):
        candidate = _report("candidate", [("code", True)])
        for issue in ("fixture", "fingerprint", "task", "category", "error", "worker", "duplicate"):
            with self.subTest(issue=issue):
                baseline = _report("baseline", [("code", False)])
                if issue == "fixture":
                    baseline["provider"] = "stub"
                elif issue == "fingerprint":
                    baseline["benchmark_sha256"] = "b" * 64
                elif issue == "task":
                    baseline["results"][0]["id"] = "different"
                elif issue == "category":
                    baseline["results"][0]["category"] = "research"
                elif issue == "error":
                    baseline["results"][0]["error_type"] = "TimeoutError"
                elif issue == "worker":
                    baseline["results"][0]["checker_note"] = "Python worker unavailable: missing image"
                else:
                    baseline["results"] *= 2
                    baseline["task_count"] = 2
                with self.assertRaises(ValueError):
                    compare(candidate, baseline)

    def test_equal_truncation_and_invented_gate_pass_are_not_wins(self):
        left = _report("one", [("code", True)] * 5)
        right = _report("two", [("code", False)] * 5)
        for report in (left, right):
            report["results"] = [r for r in report["results"] if r["category"] == "coding"][:5]
            report["task_count"] = 5
        with self.assertRaises(ValueError):
            compare(left, right)
        low = _report("one", [("code", False)] * 39)
        baseline = _report("two", [("code", False)] * 40)
        baseline["release_gate"]["passed"] = False
        with self.assertRaises(ValueError):
            compare(low, baseline)
        low["categories"]["coding"].update(rate=1.0, passed=40)
        with self.assertRaises(ValueError):
            compare(low, baseline)

    def test_cli_keeps_inconclusive_scores_and_reports_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            candidate, baseline = Path(directory, "candidate.json"), Path(directory, "baseline.json")
            candidate.write_text(json.dumps(_report("candidate", [("code", True)])), encoding="utf-8")
            baseline.write_text(json.dumps(_report("baseline", [("code", True)])), encoding="utf-8")
            with redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main([str(candidate), str(baseline)]), 1)
            self.assertEqual(json.loads(stdout.getvalue())["overall"]["ties"], 210)
            baseline.write_text("[]", encoding="utf-8")
            with redirect_stderr(io.StringIO()) as stderr:
                self.assertEqual(main([str(candidate), str(baseline)]), 2)
            self.assertIn("Expected two JSON report objects", stderr.getvalue())

    def test_runner_fingerprints_questions_answers_and_sampling_policy(self):
        task = {"id": "one", "category": "code", "checker": "exact_match", "prompt": "q", "expected": "A"}
        reference = run_suite(StubBrain("A"), [task])["benchmark_sha256"]
        self.assertNotEqual(run_suite(StubBrain("A"), [{**task, "expected": "B"}])["benchmark_sha256"], reference)

        class LocalFixture(OpenAICompatBrain):
            def generate_stream(self, messages, params):
                yield "A"

        default_sampling = LocalFixture("http://unused", "fixture")
        provider_sampling = LocalFixture("http://unused", "fixture", send_sampling_parameters=False)
        self.assertEqual(run_suite(default_sampling, [task])["benchmark_sha256"], reference)
        self.assertNotEqual(run_suite(provider_sampling, [task])["benchmark_sha256"], reference)
