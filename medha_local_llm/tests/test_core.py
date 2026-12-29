"""Offline tests of tail-only supervised learning and the LM split."""

import tempfile
import unittest
from pathlib import Path

import torch

from medha_local_llm.model import save_checkpoint
from medha_local_llm.nivo_pilot import dialogue
from medha_local_llm.tests.test_local import fixture
from medha_local_llm.train import check_splits
from medha_local_llm.train_core import adapt, examples, rows, tune


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(260)
        self.net, self.tok = fixture(3)
        self.training = [dialogue(q, "Yes") for q in ("abc?", "abd?", "abe?")]
        self.valid = [dialogue("abf?", "Yes")]
        self.replay = [dialogue("Hi", "Hi")]

    def test_splits(self):
        a, b, c = [rows(examples(s)) for s in ("train", "validation", "test")]
        check_splits(a, b)
        check_splits(a + b, c)
        with self.assertRaises(ValueError):
            examples("all")
        for group in ("train", "validation", "test"):
            answers = [row[-1]["content"] for row in examples(group)["evidence"]]
            self.assertEqual(set(answers), {"Yes", "No", "Unknown"})
            self.assertEqual(len({answers.count(y) for y in answers}), 1)

    def test_update_is_local_and_reduces_validation_loss(self):
        before = {k: v.clone() for k, v in self.net.state_dict().items()}
        scores = adapt(self.net, self.tok, self.training, self.valid, self.replay, 12, 0.003)
        self.assertLess(scores["validation"][-1]["loss"], scores["before"]["loss"])
        changed = {k for k, v in self.net.state_dict().items() if not torch.equal(v, before[k])}
        for layer in (1, 2):
            for component in ("attention", "feed_forward"):
                self.assertTrue(any(k.startswith(f"blocks.{layer}.{component}.") for k in changed))
        self.assertFalse(any(not k.startswith(("blocks.1.", "blocks.2.")) for k in changed))

    def test_not_allowed_to_use_validation_in_replay(self):
        with self.assertRaises(ValueError):
            adapt(self.net, self.tok, self.training, self.valid, self.valid, 1, 0.01)
        with self.assertRaises(ValueError):
            adapt(self.net, self.tok, self.training, self.valid, self.replay, 0, 0.01)
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "source.pt"
            save_checkpoint(file, self.net, self.tok)
            with self.assertRaises(FileExistsError):
                tune(file, file)
            with self.assertRaises(ValueError):
                tune(file, Path(d) / "new.pt")
