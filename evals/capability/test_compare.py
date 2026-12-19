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
from evals.capability.gate import thresholds
from evals.capability.runner import run_suite


def _report(model: str, *, coding_misses: int = 0, knowledge_misses: int = 0) -> dict:
    """Use the real task IDs with synthetic outcomes, without running a model."""
    bar = thresholds()
    misses = {"coding": coding_misses, "knowledge_reasoning": knowledge_misses}
    rows = []
    categories = {name: {"passed": 0, "total": 0} for name in bar}
    for task in load_tasks():
        category = task["category"]
        summary = categories[category]
        passed = summary["total"] >= misses.get(category, 0)
        summary["total"] += 1
        summary["passed"] += int(passed)
        rows.append({"id": task["id"], "category": category, "passed": passed,
                     "error_type": None, "checker_note": ""})
    for summary in categories.values():
        summary["rate"] = summary["passed"] / summary["total"]
    return {
        "model": model, "provider": "openai_compat", "benchmark_sha256": "a" * 64,
        "task_count": len(rows), "results": rows, "categories": categories, "thresholds": bar,
        "release_gate": {"passed": all(categories[name]["rate"] >= rate for name, rate in bar.items())},
    }


class PairedComparisonTests(unittest.TestCase):
    def test_pairs_by_id_and_counts_discordant_outcomes(self):
        candidate = _report("candidate", knowledge_misses=1)
        baseline = _report("baseline", coding_misses=8, knowledge_misses=1)
        baseline["results"].reverse()
        result = compare(candidate, baseline)
        self.assertEqual(result["overall"], {"wins": 8, "losses": 0, "ties": 202})
        self.assertEqual(result["one_sided_p_value"], 1 / 256)
        self.assertTrue(result["candidate_win_on_task_bank"])

    def test_requires_significance_no_observed_regression_and_an_absolute_pass(self):
        candidate = _report("candidate", knowledge_misses=1)
        baseline = _report("baseline", coding_misses=8)
        result = compare(candidate, baseline)
        self.assertLess(result["one_sided_p_value"], 0.05)
        self.assertEqual(result["observed_category_regressions"], ["knowledge_reasoning"])
        self.assertFalse(result["candidate_win_on_task_bank"])

        candidate = _report("candidate")
        candidate["release_gate"]["passed"] = False
        self.assertFalse(compare(candidate, baseline)["candidate_win_on_task_bank"])
        few_wins = _report("candidate")
        four_losses = _report("baseline", coding_misses=4)
        self.assertFalse(compare(few_wins, four_losses)["candidate_win_on_task_bank"])

    def test_rejects_nonmatching_or_unscorable_reports(self):
        candidate = _report("candidate")
        for issue in ("fixture", "fingerprint", "task", "category", "error", "worker", "duplicate"):
            with self.subTest(issue=issue):
                baseline = _report("baseline", coding_misses=1)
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
                    baseline["results"][1] = baseline["results"][0]
                with self.assertRaises(ValueError):
                    compare(candidate, baseline)

    def test_rejects_matching_but_incomplete_banks_and_stale_pass_flags(self):
        candidate = _report("candidate")
        baseline = _report("baseline", coding_misses=8)
        for report in (candidate, baseline):
            report["results"].pop()
            report["task_count"] -= 1
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            compare(candidate, baseline)

        candidate = _report("candidate", coding_misses=25)
        candidate["release_gate"]["passed"] = True
        with self.assertRaisesRegex(ValueError, "below"):
            compare(candidate, _report("baseline", coding_misses=36))
        candidate = _report("candidate")
        candidate["thresholds"]["coding"] = 0
        with self.assertRaisesRegex(ValueError, "thresholds"):
            compare(candidate, _report("baseline"))

    def test_whitespace_cannot_create_a_second_model_identity(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            compare(_report("lab-model"), _report(" lab-model ", coding_misses=10))

    def test_cli_keeps_inconclusive_scores_and_reports_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            candidate, baseline = Path(directory, "candidate.json"), Path(directory, "baseline.json")
            candidate.write_text(json.dumps(_report("candidate")), encoding="utf-8")
            baseline.write_text(json.dumps(_report("baseline")), encoding="utf-8")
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
