import tempfile
import unittest
from pathlib import Path

import torch

from medha_local_llm.coding_pilot import passes, run_pilot, supervised_batch, tasks
from medha_local_llm.tokenizer import ByteBPETokenizer


class CodingPilotTests(unittest.TestCase):
    def test_examples_are_disjoint_and_evaluator_accepts_only_the_intended_function(self):
        train, evaluation = tasks()
        self.assertTrue(train and evaluation)
        self.assertTrue({(t.operation, t.value) for t in train}.isdisjoint((t.operation, t.value) for t in evaluation))
        for task in train + evaluation:
            self.assertTrue(passes(task, task.answer))
        task = evaluation[0]
        self.assertFalse(passes(task, "def solve(x):\n    return x"))
        self.assertFalse(passes(task, "def solve(x):\n    return abs(x)"))
        self.assertFalse(passes(task, task.answer + "counter = 7"))

    def test_supervision_masks_prompt_and_pads_only_ignored_targets(self):
        train, _ = tasks()
        tokenizer = ByteBPETokenizer()
        inputs, targets = supervised_batch(tokenizer, [train[0], train[-1]])
        self.assertEqual(inputs.shape, targets.shape)
        for task, row in zip((train[0], train[-1]), targets):
            self.assertEqual(row[row.ne(-100)].tolist(), tokenizer.encode(task.answer) + [tokenizer.eos_token_id])

    def test_native_training_smoke_records_no_external_data_and_reloads_checkpoint(self):
        threads = torch.get_num_threads()
        try:
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "run"
                result = run_pilot(output, {"listed_sources": 0, "catalogue_rows_used_for_training": 0}, steps=2)
                self.assertEqual(result["catalogue"]["catalogue_rows_used_for_training"], 0)
                self.assertEqual(result["baseline"]["total"], result["trained"]["total"])
                self.assertFalse(result["production_promotion_eligible"])
                checkpoint = torch.load(output / "coding-pilot.pt", weights_only=True)
                metadata = checkpoint["training"]["coding_pilot"]
                self.assertEqual(metadata["dataset_sha256"], result["dataset_sha256"])
                self.assertTrue((output / "report.json").is_file())
        finally:
            torch.set_num_threads(threads)
