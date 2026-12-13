"""Offline checks for the native specialist. No application source runs on the host."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from medha_local_llm import coding_specialist as coding


class CodingSpecialistTests(unittest.TestCase):
    def test_split_holds_out_intervals_across_languages_repairs_and_prompts(self):
        training, held_out = coding.examples()
        seen = {(task.low, task.high) for task in training}
        unseen = {(task.low, task.high) for task in held_out}
        self.assertEqual((len(seen), len(unseen)), (20, 5))
        self.assertTrue(seen.isdisjoint(unseen))
        self.assertEqual(len({t.prompt for t in training + held_out}), len(training) + len(held_out))
        self.assertTrue({t.answer for t in training}.isdisjoint(t.answer for t in held_out))
        self.assertNotIn(3, {t.wording for t in training})
        self.assertEqual({t.wording for t in held_out}, {0, 3})
        self.assertEqual({t.repair for t in held_out}, {False, True})
        self.assertEqual({t.language for t in held_out}, {"Python", "TypeScript"})

    def test_adaptation_uses_new_phrasings_on_training_intervals_only(self):
        training, held = coding.examples()
        varied = coding.varied_training(training)
        self.assertGreater(len(varied), len(training))
        self.assertEqual({(t.low, t.high) for t in varied}, {(t.low, t.high) for t in training})
        self.assertEqual(len({t.prompt for t in varied + held}), len(varied) + len(held))
        self.assertNotIn(3, {t.wording for t in varied})

    def test_reference_passes_and_every_seeded_defect_fails_the_behavior_check(self):
        for split in coding.examples():
            for task in split:
                self.assertEqual(coding.check(task, task.answer), "pass")
                if task.repair:
                    mutated = task.answer.replace(task.condition(), task.condition(broken=True))
                    self.assertEqual(coding.check(task, mutated), "behavior")
                    self.assertIn(task.condition(broken=True), task.prompt)

    def test_output_cannot_change_ownership_or_smuggle_additional_code(self):
        for language in coding.LANGUAGES:
            task = coding.Request(language, 1, 7, True, False, False, 0)
            for text in (
                task.answer.replace(task.path, "../other"),
                task.answer.replace('"files":{', '"files":{"other.py":"unowned",'),
                task.answer.replace('"issues":[]', '"issues":["blocked"],"issues":[]'),
                task.answer.replace('"issues":[]', '"issues":["blocked"]'),
                task.answer.replace("value >= 1", "value >= 01"),
                task.answer.replace("value >= 1", "open('log')"),
                task.answer.replace(task.condition(), task.condition() + "; run()"),
                task.answer + " trailing text",
                "[" * 2000,
            ):
                self.assertNotEqual(coding.check(task, text), "pass")

    def test_one_step_reloads_and_records_corpus_and_predictions(self):
        training, held_out = coding.examples()
        tiny = (training[:12] + training[-12:], held_out[:1] + held_out[-1:])
        old_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            with tempfile.TemporaryDirectory() as directory, patch.object(coding, "examples", return_value=tiny):
                folder = Path(directory) / "new"
                report = coding.train(folder, steps=1)
                self.assertEqual(report["before"]["all"]["total"], 2)
                self.assertEqual(report["after"]["all"]["total"], 2)
                self.assertFalse(report["production_promotion_eligible"])
                self.assertEqual(report["external_examples"], 0)
                self.assertEqual(report, json.loads((folder / "report.json").read_text(encoding="utf-8")))
                for key, filename in (("checkpoint", "coding-specialist.pt"),
                                      ("predictions", "predictions.json"), ("dataset", "original.json")):
                    self.assertEqual(report[key + "_sha256"], hashlib.sha256((folder / filename).read_bytes()).hexdigest())
                adapted = coding.train(Path(directory) / "adapted", steps=1, adapt_steps=1)
                self.assertEqual(adapted["before_adaptation"], report["after"])
                with self.assertRaises(FileExistsError):
                    coding.train(folder, steps=1)
                with self.assertRaises(ValueError):
                    coding.train(folder, steps=5001)
        finally:
            torch.set_num_threads(old_threads)
