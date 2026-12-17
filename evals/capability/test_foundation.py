import copy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from backend.medha_brain import StubBrain
from evals.capability import foundation, runner


class FoundationTests(unittest.TestCase):
    def setUp(self):
        self.tasks = [
            {"id": str(i), "category": "knowledge_reasoning", "prompt": "example", "checker": "exact_match",
             "expected": "A"} for i in range(12)
        ]
        mock = patch.object(foundation, "load_tasks", return_value=self.tasks)
        mock.start()
        self.addCleanup(mock.stop)

    def reports(self, key):
        model = foundation.PROFILES[key]
        parts = []
        for i in range(foundation.PARTS):
            report = runner.run_suite(StubBrain("A"), self.tasks[i::foundation.PARTS])
            parts.append({"index": i, "model": model.model, "profile": key, "manifest_sha256": model.digest,
                          "benchmark_sha256": report["benchmark_sha256"], "results": report["results"],
                          "generation": asdict(runner.GENERATION)})
        return parts

    def test_matches_unsplit_scores_and_fingerprint(self):
        expected = runner.run_suite(StubBrain("A"), self.tasks)
        actual = foundation.combine("qwen3-4b", self.reports("qwen3-4b")[::-1])
        for key in ("categories", "task_count", "generation", "benchmark_sha256"):
            self.assertEqual(actual[key], expected[key])
        self.assertEqual([r["id"] for r in actual["results"]], [r["id"] for r in self.tasks])

    def test_mixed_partitions_and_unscored_rows_fail_closed(self):
        key = "qwen3-4b"
        original = self.reports(key)
        for altered in (original[:-1], original[:-1] + [original[0]], self.reports("qwen25-7b")):
            with self.assertRaises(ValueError):
                foundation.combine(key, altered)
        for field, value in (("manifest_sha256", "0"*64), ("benchmark_sha256", "a"*64),
                             ("generation", {}), ("model", "other"), ("results", [])):
            altered = copy.deepcopy(original)
            altered[0][field] = value
            with self.assertRaises(ValueError):
                foundation.combine(key, altered)
        for field, value in (("error_type", "timeout"), ("checker_note", "worker unavailable: tool"),
                             ("passed", 1), ("category", "coding"), ("id", "other")):
            altered = copy.deepcopy(original)
            altered[0]["results"][0][field] = value
            with self.assertRaises(ValueError):
                foundation.combine(key, altered)

    def test_absent_category_blocks_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for key in foundation.PROFILES:
                for part in self.reports(key):
                    (root / f"{key}-{part['index']}.json").write_text(json.dumps(part))
            foundation.summarize(root, root/"out")
            paired = json.loads((root/"out"/"paired.json").read_text())
            self.assertFalse(paired["candidate_passed_capability_gate"])
            self.assertFalse(paired["candidate_win_on_task_bank"])
