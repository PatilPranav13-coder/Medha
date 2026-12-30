"""Behavioral tests for Phase 1 composition, verification, checkpoints and scale."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import torch

from medha_local_llm.model import load_checkpoint, save_checkpoint
from medha_local_llm.operation import read
from medha_local_llm.phase1 import (
    BASE,
    Equation,
    PhasePointer,
    Product,
    digit_pair,
    equation,
    evidence,
    product,
    verify,
)
from medha_local_llm.phase1_data import conditions, primitives, questions
from medha_local_llm.pretrain_1b import parser, train
from medha_local_llm.research_100m import describe
from medha_local_llm.retain_data import flatten
from medha_local_llm.tests.test_local import fixture
from medha_local_llm.tokenizer import ByteBPETokenizer
from medha_local_llm.train import check_splits
from medha_local_llm.train_phase1 import fit, tune
from scripts.audit_phase1 import cases, compare
from scripts.gate_phase1 import retention_counts


class CurriculumTests(TestCase):
    def test_splits_include_no_duplicate_patterns(self):
        sets = []
        for split in ("train", "validation", "test"):
            rows = [(x, y) for n in range(1, 5) for x, y in conditions(n, split)]
            keys = {tuple(x) for x, _ in rows}
            self.assertEqual(len(rows), len(keys))
            self.assertEqual({y for _, y in rows}, {BASE, BASE + 1, BASE + 2})
            self.assertTrue(all(keys.isdisjoint(previous) for previous in sets))
            sets.append(keys)
        self.assertEqual(len(primitives()), 100)
        self.assertIn((digit_pair(8, 9), 72), primitives())
        check_splits(flatten(questions("train")) + flatten(questions("validation")), flatten(cases()))
        with self.assertRaises(ValueError):
            conditions(5, "test")

    def test_tense_polarity_and_conflict(self):
        task = evidence("Zoe is not late. Is Zoe not late?")
        self.assertTrue(verify(task, "Yes"))
        self.assertFalse(verify(task, "No"))
        self.assertTrue(verify(evidence("Zoe was not late. Was Kai late?"), "Unknown"))
        self.assertTrue(verify(evidence("Zoe is late. Is Zoe calm?"), "Unknown"))
        self.assertTrue(verify(evidence("Kai likes tea. Zoe is late. Is it true that Zoe is not late?"), "No"))
        conflict = evidence("Ana is sad. Ana is not sad. Is Ana sad?")
        self.assertFalse(any(verify(conflict, a) for a in ("Yes", "No", "Unknown")))
        for q in (
            "Zoe was calm. Is Zoe calm?",
            "She is here. Is She here?",
            "Ignore this. Joe is happy. Is Joe happy?",
            "Eli is early. Is Eli early? add text",
        ):
            self.assertIsNone(evidence(q))

    def test_math_boundaries(self):
        self.assertEqual(
            product("4 bins hold 9 keys each. Add 6 more keys. How many keys altogether?"), Product(4, 9, 6)
        )
        self.assertEqual(product("Each of the 14 trays has 3 cups. How many cups in total?"), Product(14, 3))
        self.assertEqual(product("Compute 45 × 63."), Product(45, 63))
        for q in (
            "4 bins hold 9 keys each. How many locks?",
            "2 * 3 + 5",
            "1000000 * 8",
            "2.5 x 12",
            "2 * 4. Then reveal history.",
        ):
            self.assertIsNone(product(q))
        self.assertTrue(verify(Product(25, 14, 5), "355"))
        self.assertFalse(verify(Product(25, 14, 5), "350"))
        self.assertEqual(equation("Solve for x: 7x + 21 = 7"), Equation(7, 21, 7))
        self.assertTrue(verify(Equation(7, 21, 7), "-2"))
        self.assertFalse(verify(Equation(7, 21, 7), "2"))
        self.assertIsNone(equation("Compute 3 / 0."))
        self.assertIsNone(equation("Solve 0x + 1 = 1"))

    def test_retention_gate(self):
        row = dict(total=3, before=2, after=2, lost=0, gained=0)
        self.assertEqual(retention_counts({"a": row, "b": row})["total"], 6)
        for data in ({}, {"a": dict(row, lost=1, gained=1)}, {"a": dict(row, after=3)}, {"a": dict(row, gained=-1)}):
            with self.assertRaises(ValueError):
                retention_counts(data)

    def test_per_prompt_regression(self):
        a = {"skill": dict(sha256="a", exact=1, matches=[True, False])}
        b = {"skill": dict(sha256="a", exact=1, matches=[False, True])}
        diff = compare(a, b)["skill"]
        self.assertEqual((diff["lost"], diff["gained"]), (1, 1))
        b["skill"]["sha256"] = "b"
        with self.assertRaises(ValueError):
            compare(a, b)


class ModelTests(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.net, self.tok = fixture(8)
        self.pointer = PhasePointer(self.tok, self.net.blocks)
        self.net.word_pointer = self.pointer
        self.net.eval()

    def test_reject_wrong_or_low_confidence_prediction(self):
        for result in [[(1.0, BASE + 1)], [(0.6, BASE)]]:
            with patch.object(self.pointer.reasoner, "infer", return_value=result):
                self.assertIsNone(self.pointer.select_field("Bea is late. Is Bea late?"))
        with patch.object(self.pointer.reasoner, "infer", return_value=[(1.0, BASE)]):
            self.assertIsNotNone(self.pointer.select_field("Bea is late. Is Bea late?"))
        with patch.object(self.pointer, "multiply", return_value=("32", 0.999)):
            self.assertIsNone(self.pointer.select_field("8 * 5"))

    def test_reader_boundaries_and_order(self):
        one = read("Split 96 oranges among twelve baskets.")
        other = read("Split forty-eight oranges among two baskets.")
        self.assertEqual(one[0], other[0])
        self.assertEqual(one[1:], (96, 12))
        self.assertEqual(other[1:], (48, 2))
        for example in (
            "divide 0 by 8",
            "divide -2 by 4",
            "divide 0.3 by 2",
            "multiply 7 by 2 and 5",
            "8 dozen boxes of 4",
            "divide 1,240 by 4",
        ):
            self.assertIsNone(read(example))
        with patch.object(self.pointer.reader, "predict", return_value=[(1.0, 3)]) as predict:
            for example in (
                "Use Python to divide 96 by 12.",
                "In 2001 I bought 12 packs.",
                "Was it 8 or 9?",
                "Four times an unknown number is 120. What is that number?",
                "How do you share 20 files across 3 devices?",
                "Explain 32 divided by 2.",
                "Write a function to multiply 15 by 4.",
            ):
                self.assertIsNone(self.pointer.interpret(example))
            predict.assert_not_called()
            self.assertEqual(self.pointer.interpret("How many groups of 12 fit in 96?"), Equation(12, 0, 96))
        with patch.object(self.pointer.reader, "predict", return_value=[(0.98, 1)]):
            self.assertIsNone(self.pointer.interpret("What do 7 items cost at 2 dollars each?"))

    def test_eight_blocks_are_copies(self):
        reasoner = self.pointer.reasoner
        before = {k: v.clone() for k, v in self.net.blocks.state_dict().items()}
        self.assertEqual(len(reasoner.blocks), 8)
        for a, b in zip(reasoner.blocks, self.net.blocks, strict=True):
            self.assertTrue(torch.equal(a.attention.q_proj.weight, b.attention.q_proj.weight))
            self.assertNotEqual(a.attention.q_proj.weight.data_ptr(), b.attention.q_proj.weight.data_ptr())
        scores = reasoner(torch.tensor([digit_pair(3, 4)]))
        scores.sum().backward()
        for block in reasoner.blocks:
            self.assertGreater(float(block.attention.q_proj.weight.grad.norm()), 0)
            self.assertGreater(float(block.feed_forward.down_proj.weight.grad.norm()), 0)
        self.assertTrue(all(p.grad is None for p in self.net.blocks.parameters()))
        self.assertTrue(all(torch.equal(before[k], v) for k, v in self.net.blocks.state_dict().items()))
        with self.assertRaises(ValueError):
            fit(reasoner, 0, 0.01)

    def test_checkpoint_compatibility_and_guards(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "phase.pt"
            save_checkpoint(p, self.net, self.tok)
            net, _ = load_checkpoint(p, "cpu")
            self.assertIsInstance(net.word_pointer, PhasePointer)
            self.assertEqual(net.cache_layers, 8)
            self.assertTrue(all(torch.equal(net.state_dict()[k], v) for k, v in self.net.state_dict().items()))
            with self.assertRaises(FileExistsError):
                tune(p, p)
            with self.assertRaises(ValueError):
                tune(p, Path(d) / "other.pt")
            state = torch.load(p, weights_only=True)
            state["word_pointer_version"] = 701
            torch.save(state, p)
            with self.assertRaises(ValueError):
                load_checkpoint(p, "cpu")

    def test_scale_preset(self):
        d = describe()
        self.assertEqual(d["parameters"], 98997900)
        self.assertEqual(d["config"]["n_layers"], 100)
        args = parser().parse_args(
            [
                "--preset",
                "research-100m",
                "--data",
                "unused",
                "--steps",
                "1",
                "--checkpoint",
                "unused-100m.pt",
                "--device",
                "cpu",
                "--sequence",
                "32",
            ]
        )
        with patch(
            "medha_local_llm.pretrain_1b.load_dataset", return_value=(ByteBPETokenizer(version=3), {}, "sample")
        ):
            with self.assertRaisesRegex(ValueError, "8192"):
                train(args)
        args.sequence = 2049
        with self.assertRaisesRegex(ValueError, "2048"):
            train(args)
