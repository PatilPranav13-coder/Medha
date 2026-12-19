"""Tests on original fixtures and small random weights. No downloaded model."""
import hashlib
import re
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from backend.medha_brain import MedhaExperimentalBrain
from evals.capability.runner import GENERATION
from medha_local_llm import dialogue_lab as lab
from medha_local_llm import symbols, interval_lab
from medha_local_llm.train_symbols import train


class NativeSkillTests(unittest.TestCase):
    def test_zero_temperature_native_benchmark_is_greedy(self):
        model = lab.MedhaTransformer(lab.ModelConfig(vocab_size=262, block_size=32, n_embed=16, n_heads=2,
                                                     n_kv_heads=1, n_layers=1, dropout=0.))
        brain = MedhaExperimentalBrain("", max_output_tokens=3)
        brain._loaded = model, lab.ByteBPETokenizer(), torch.device("cpu")
        before = torch.get_rng_state()
        with patch.object(model, "generate", wraps=model.generate) as generate:
            list(brain.generate_stream([{"role": "user", "content": "Hi"}], GENERATION))
            self.assertEqual(generate.call_args.kwargs["top_k"], 1)
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_transfer_intervals_exclude_all_evaluation_bounds(self):
        initial, held = interval_lab.examples()
        training = interval_lab.expanded_training(interval_lab.varied_training(initial))
        self.assertEqual(len(training), 7680)
        seen = {(t.low, t.high) for t in training}
        self.assertNotIn(3, {t.wording for t in training})
        for group in (held, interval_lab.transfer(held), interval_lab.transfer(held, 53)):
            self.assertTrue(seen.isdisjoint((t.low, t.high) for t in group))

    def test_holdout_pair_and_full_conversation_are_unseen(self):
        training, held = lab.cases()
        training += lab.augment(training) + lab.curriculum(training)
        self.assertEqual(len(held), 312)
        self.assertTrue({i.pair for i in training}.isdisjoint(i.pair for i in held))
        keys = {tuple(q for q, _ in i.turns) for i in training}
        for item in held + lab.transfer(held):
            self.assertNotIn(tuple(q for q, _ in item.turns), keys)

    def test_split_source_training_excludes_individual_evaluation_records(self):
        training, held = lab.cases(reserve_readings=True)
        warmup = [i for i in lab.curriculum(training) if i.kind != "short"]
        train = lab.individual_training(lab.question_first(training + lab.augment(training)))
        prompts = {item.turns[0][0] for item in train + lab.question_first(warmup)}
        for case in lab.question_first(held + lab.transfer(held)):
            if len(case.turns) != 1:
                continue
            parts = lab.split_sources(case.turns[0][0])
            self.assertEqual(len(parts), 2)
            for part in parts:
                self.assertNotIn(part, prompts)
        def measurements(items):
            return {pair for item in items for question, _ in item.turns
                    for pair in re.findall(r"(\w+) sensor (?:measured|recorded) (\d+) V", question)}

        self.assertTrue(measurements(held))
        self.assertTrue(measurements(held).isdisjoint(measurements(train + warmup)))
        first = {p.partition(" [1] ")[2] or p.partition(" [2] ")[2] for p in prompts}
        for case in lab.question_first(held):
            if len(case.turns) == 1:
                for part in lab.split_sources(case.turns[0][0]):
                    self.assertNotIn(part.partition(" [1] ")[2] or part.partition(" [2] ")[2], first)

    def test_source_conflicts_and_unfinished_responses_are_misses(self):
        prompt = [{"role": "user", "content": "Question [1] record [2] other"}]
        for generated, expected in [(["a", "b"], None), ([None, lab.UNKNOWN], None),
                                    ([lab.UNKNOWN, lab.UNKNOWN], lab.UNKNOWN), ([lab.UNKNOWN, "answer"], "answer")]:
            with patch.object(lab, "answer_batch", return_value=generated):
                self.assertEqual(lab.answer_individually(None, None, [prompt]), [expected])

    def test_autoregressive_evaluation_never_fills_in_reference_or_drops_misses(self):
        scenario = lab.Scenario("chat", (("Hello", "Hi"), ("Remember?", "Yes")), ("1", "2"))
        with patch.object(lab, "answer_batch", side_effect=[["Wrong"], [None]]) as answer:
            result = lab.evaluate(None, None, [scenario])
            self.assertEqual(answer.call_args.args[2][0][1]["content"], "Wrong")
            self.assertEqual(result["exact"]["chat"], {"passed": 0, "total": 1})
            self.assertEqual(result["incomplete_turns"], 1)

    def test_symbol_checkpoint_round_trip_and_trust_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "vision"
            report = train(directory, 1)
            path = directory / "symbols.pt"
            net = symbols.load(path, report["sha256"])
            self.assertIsNone(net.recognize(bytes(1024)))
            self.assertIsNone(net.recognize(bytes([255])*1024))
            with self.assertRaises(ValueError):
                net.recognize(bytes(1023))
            for shape, stroke in (("invalid", 4), ("merge", 1), ("data", 7), ("data", 4.0)):
                with self.assertRaises(ValueError):
                    net.png(shape, stroke)
            with patch.object(torch, "load") as read:
                with self.assertRaises(ValueError):
                    symbols.load(path, "0"*64)
                path.write_bytes(bytes(1_000_001))
                with self.assertRaises(ValueError):
                    symbols.load(path, hashlib.sha256(path.read_bytes()).hexdigest())
                read.assert_not_called()
            data = {"version": symbols.VERSION, "labels": symbols.LABELS, "model": net.state_dict()}
            next(iter(data["model"].values())).fill_(float("nan"))
            for obj in (data, {**data, "labels": tuple(reversed(symbols.LABELS))}):
                torch.save(obj, path)
                with self.assertRaises(ValueError):
                    symbols.load(path, hashlib.sha256(path.read_bytes()).hexdigest())
