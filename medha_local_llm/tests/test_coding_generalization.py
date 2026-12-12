from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from backend.medha_brain import MedhaExperimentalBrain
from evals.capability.runner import run_suite
from medha_local_llm.coding_generalization import abstract_example, abstract_prompt, bind_code, corpus, passes, train


class CodingGeneralizationTests(unittest.TestCase):
    def test_instances_are_disjoint_and_long_wording_is_held_out(self):
        for mixed_wording in (False, True):
            with self.subTest(mixed_wording=mixed_wording):
                splits = corpus(mixed_wording)
                groups = [{(row.family, row.arguments) for row in split} for split in splits.values()]
                self.assertEqual(len(set.union(*groups)), sum(map(len, groups)))
                self.assertNotIn("unseen_long", {row.wording for row in splits["train"]})
                for name in ("validation", "test"):
                    self.assertIn("unseen_long", {row.wording for row in splits[name]})
                self.assertTrue(all(passes(row, row.answer) for split in splits.values() for row in split))
                challenge = [row for row in splits["test"] if row.wording == "new_challenge"]
                self.assertEqual(len(challenge), 40 if mixed_wording else 0)
                for row in challenge:
                    abstract_example(row)

    def test_checker_does_not_execute_arbitrary_calls_and_checks_negative_rounding(self):
        sample = next(row for row in corpus()["test"] if row.family == "floor_shift")
        a, b = sample.arguments
        self.assertTrue(passes(sample, sample.answer))
        self.assertFalse(passes(sample, f"def solve(x):\n    return int((x + {a}) / {b})"))
        self.assertFalse(passes(sample, "def solve(x):\n    return x // 0"))
        self.assertFalse(passes(sample, "def solve(x):\n    return min(x, other())"))

    def test_number_binding_only_restores_literals_and_preserves_model_operation(self):
        for row in corpus()["test"]:
            abstract = abstract_example(row)
            prompt, bindings = abstract_prompt(row.prompt)
            self.assertEqual(prompt, abstract.prompt)
            self.assertEqual(tuple(bindings.values()), row.arguments)
            self.assertTrue(passes(row, bind_code(abstract.answer, bindings)))
        sample = next(row for row in corpus()["test"] if row.family == "clamp")
        _, bindings = abstract_prompt(sample.prompt)
        wrong = bind_code("def solve(x):\n    return x + input_value_a", bindings)
        self.assertFalse(passes(sample, wrong))
        with self.assertRaises(ValueError):
            abstract_prompt("Use a factor of 2.5.")

    def test_reloaded_weights_can_run_the_greedy_capability_harness(self):
        threads = torch.get_num_threads()
        try:
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "run"
                fixture = {name: rows[:2] for name, rows in corpus().items()}
                with patch("medha_local_llm.coding_generalization.corpus", return_value=fixture):
                    result = train(output, steps=2, threads=1)
                checkpoint = output / "medha-coding-generalization.pt"
                saved = torch.load(checkpoint, weights_only=True)
                self.assertEqual(saved["training"]["coding_generalization"]["dataset_sha256"], result["dataset_sha256"])
                self.assertEqual(result["trained"]["total"], 2)
                self.assertFalse(result["production_promotion_eligible"])
                brain = MedhaExperimentalBrain(str(checkpoint), max_output_tokens=4)
                score = run_suite(brain, [
                    {"id": "one", "category": "fixture", "checker": "exact_match", "prompt": "Hello", "expected": "Hello"},
                ])
                self.assertIsNone(score["results"][0]["error_type"])
        finally:
            torch.set_num_threads(threads)
