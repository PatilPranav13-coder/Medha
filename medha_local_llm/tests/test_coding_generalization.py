from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from backend.medha_brain import MedhaExperimentalBrain
from evals.capability.runner import run_suite
from medha_local_llm.coding_generalization import (
    FAMILIES, abstract_example, abstract_prompt, balanced_corpus, bind_code, corpus, family_groups,
    passes, train, transfer_panel,
)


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


    def test_balanced_validation_covers_all_skills_without_changing_the_test_bank(self):
        splits = balanced_corpus()
        self.assertEqual(splits["test"], corpus(mixed_wording=True)["test"])
        for name in ("train", "validation"):
            groups = family_groups(splits[name])
            self.assertEqual(sum(map(len, groups)), len(splits[name]))
            for family, group in zip(FAMILIES, groups):
                self.assertEqual({splits[name][int(i)].family for i in group}, {family})
        with self.assertRaises(ValueError):
            family_groups(splits["train"][:2])
        keys = [{(x.family, x.arguments) for x in split} for split in splits.values()]
        self.assertEqual(len(set.union(*keys)), sum(map(len, keys)))
        prompts = [{row.prompt for row in split} for split in splits.values()]
        self.assertEqual(len(set.union(*prompts)), sum(map(len, prompts)))
        self.assertEqual(len(prompts[0]), len(splits["train"]))
        self.assertTrue(all(passes(x, x.answer) for split in splits.values() for x in split))
        extra = transfer_panel(splits["test"])
        self.assertEqual(len(extra), 64)
        self.assertTrue(all(passes(x, x.answer) and (x.family, x.arguments) not in keys[0] | keys[1]
                            and x.prompt not in set.union(*prompts) for x in extra))
        with self.assertRaisesRegex(ValueError, "without an adapter"):
            train(Path("unused"), steps=1, threads=1, number_binding=True, balanced=True)

    def test_baseline_evaluation_cannot_change_learned_weights(self):
        # Even greedy decoding can advance PyTorch's random number generator.
        threads = torch.get_num_threads()
        try:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                fixture = {key: rows[:16] if key == "train" else rows[:2] for key, rows in corpus().items()}
                with patch("medha_local_llm.coding_generalization.corpus", return_value=fixture):
                    first = root / "a" / "medha-coding-generalization.pt"
                    train(first.parent, steps=2, threads=1)
                    second = root / "b" / first.name
                    report = train(second.parent, steps=2, threads=1, baseline_path=first)
                self.assertEqual(report["prior_checkpoint"]["total"], 2)
                self.assertEqual(report["test_prompts_seen_in_training"], 0)
                a, b = (torch.load(p, weights_only=True) for p in (first, second))
                for name, tensor in a["model"].items():
                    self.assertTrue(torch.equal(tensor, b["model"][name]), name)
        finally:
            torch.set_num_threads(threads)
