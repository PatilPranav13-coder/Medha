from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from medha_local_llm import tutor, vision
from medha_local_llm.language_adapter import make_adapter
from medha_local_llm.model import MedhaTransformer, ModelConfig
from medha_local_llm.tokenizer import ByteBPETokenizer


class TutorTests(unittest.TestCase):
    def test_counterfactuals_and_holdouts(self):
        splits = [tutor.lessons(key) for key in ("train", "dev", "test")]
        self.assertEqual([len(split) for split in splits], [168, 42, 70])
        for key in ("key", "history"):
            groups = [{getattr(i, key) for i in split} for split in splits]
            self.assertEqual(sum(map(len, groups)), len(set.union(*groups)))
        for split in splits:
            for i in range(0, len(split), 7):
                a, b, c = split[i:i+3]
                self.assertEqual(a.history[0].splitlines()[:2], b.history[0].splitlines()[:2])
                self.assertEqual(c.answer, "unknown")
                for item in [a, b]:
                    val, unit, source = item.answer.split()
                    self.assertIn(val + " " + unit, item.history[0].splitlines()[int(source[1])-1])

    def test_replay_and_audit_are_separate(self):
        training = tutor.curriculum()
        self.assertEqual(len(training), 372)
        self.assertEqual(len({i.history for i in training}), len(training))
        blocked = {row.key for row in training}
        histories = {row.history for row in training}
        for split in ("dev", "test", "audit"):
            rows = tutor.lessons(split)
            self.assertTrue(blocked.isdisjoint(row.key for row in rows))
            self.assertTrue(histories.isdisjoint(row.history for row in rows))
            blocked.update(row.key for row in rows)
            histories.update(row.history for row in rows)
        for i in range(0, len(rows), 7):
            self.assertTrue(rows[i].answer.startswith("-"))
            self.assertFalse(rows[i+1].answer.startswith("-"))
            self.assertEqual(rows[i+2].answer, "unknown")

    def test_keep_backbone_and_parent_unchanged(self):
        import copy
        torch.manual_seed(123)
        codec = ByteBPETokenizer()
        net = MedhaTransformer(ModelConfig(vocab_size=codec.vocab_size, n_embed=16, n_layers=1, n_heads=2,
                                          n_kv_heads=1, block_size=1024, dropout=0.)).eval().requires_grad_(False)
        original = copy.deepcopy(net.state_dict())
        parent = make_adapter(net).requires_grad_(False)
        weights = copy.deepcopy(parent.state_dict())
        next_adapter = copy.deepcopy(parent)
        data = tutor.features(net, codec, tutor.lessons("train")[:1])
        curve = tutor.adapt(net, next_adapter, data, data, 10)
        self.assertLess(min(row["nll"] for row in curve), curve[0]["nll"])
        self.assertFalse(torch.equal(next_adapter.b.weight, parent.b.weight))
        torch.testing.assert_close(net.state_dict(), original)
        torch.testing.assert_close(parent.state_dict(), weights)
        with self.assertRaises(ValueError):
            tutor.adapt(net.train(), next_adapter, data, data)

    def test_vision_rejects_unsafe_or_corrupt_assets_before_loading(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp, patch.object(torch, "load") as load:
            path = Path(tmp)
            (path / vision.LABELS).write_bytes(b"one")
            (path / vision.MODEL).write_bytes(b"wrong")
            with patch.dict(vision.FILES, {vision.LABELS: ("unused", 3, hashlib.sha256(b"one").hexdigest()),
                                           vision.MODEL: ("unused", 5, "0"*64)}):
                with self.assertRaises(ValueError):
                    vision.Classifier(path)
                with self.assertRaises(ValueError):
                    vision.setup(path)
            load.assert_not_called()
            with self.assertRaises(ValueError):
                object.__new__(vision.Classifier).classify(b"wrong")

    def test_paired_evaluation_requires_exact_benchmark_and_keeps_only_scores(self):
        from evals.capability import tutor as bench
        with tempfile.TemporaryDirectory() as root:
            archive = Path(root) / "archive.zip"
            archive.write_bytes(b"other")
            with self.assertRaises(ValueError):
                bench.original(archive, 0)
        row = dict(id="sample", category="test", passed=True, checker_note="", error_type=None)
        old = dict(index=0, after=[row], adapter_truncated=1, fingerprint="original")
        report = dict(benchmark_sha256="original", results=[dict(row, prompt="private", output="private")])
        paired = bench.pair(old, report, "test", 0)
        self.assertEqual(paired["after"], [row])
        self.assertEqual(paired["before"], [row])
        report["benchmark_sha256"] = "new"
        with self.assertRaises(ValueError):
            bench.pair(old, report, "test", 0)
