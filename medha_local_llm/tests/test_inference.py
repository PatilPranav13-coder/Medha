"""Small synthetic fixtures for the fifth optional readout."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from medha_local_llm.deduction import MAX_NODES, clauses
from medha_local_llm.inference_data import examples
from medha_local_llm.inference_pointer import RESPOND, InferencePointer, terms
from medha_local_llm.model import load_checkpoint, save_checkpoint
from medha_local_llm.nivo_pilot import dialogue
from medha_local_llm.recovery_pointer import predicate
from medha_local_llm.tests.test_local import fixture
from medha_local_llm.train_inference import fit_graph, tune
from medha_local_llm.train_recovery import comparisons, fit
from scripts.audit_inference import original, rules, transfer
from scripts.audit_informal import SCENARIOS


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            cls.net, cls.tok = fixture()
            torch.manual_seed(42)
            head = InferencePointer(cls.tok)
            cls.metrics = fit_graph(head.logic)
            data = comparisons()
            fit(head.order, [(predicate(text), label) for text, label in data], 450)
            for i, text in enumerate(sorted(text for text, label in data if label)):
                head.accepted_predicates[i, : len(text)] = torch.tensor(list(text.encode()))
            cls.net.word_pointer = cls.head = head.eval()

    def answer(self, text):
        plan = self.head.select_field(text)
        self.assertIsNotNone(plan, text)
        ids, _ = plan
        self.assertEqual(ids[-1], self.tok.eos_token_id)
        return self.tok.decode(ids[:-1])

    def test_unseen_graphs_and_depth(self):
        self.assertEqual(self.metrics["validation_exact"], 256)
        self.assertGreater(self.metrics["min_confidence"], 0.9)
        words = "pin oak elm fir ash pine yew palm gum".split()
        facts = " ".join(f"Every {a} is a {b}." for a, b in zip(words, words[1:]))
        self.assertEqual(self.answer(facts + " Is every pin a gum?"), "Yes")
        with self.assertRaises(ValueError):
            self.head.logic(torch.zeros(MAX_NODES + 1, MAX_NODES + 1, 3))

    def test_named_witness_and_disjointness(self):
        facts = "Every miner is a worker. No worker is a robot. Every android is a robot."
        self.assertEqual(self.answer(facts + " Is every worker a miner?"), "Unknown")
        self.assertEqual(self.answer(facts + " Is every miner an android?"), "Unknown")
        facts += " Nora is a miner."
        self.assertEqual(self.answer(facts + " Is every miner an android?"), "No")
        self.assertEqual(self.answer(facts + " Is Nora an android?"), "No")
        self.assertEqual(self.answer(facts + " Is Nora a worker?"), "Yes")
        self.assertEqual(self.answer(facts + " Is Mel a worker?"), "Unknown")
        self.assertEqual(self.answer(facts + " Nora is a robot. Is Nora a worker?"), "Unknown")

    def test_conditional_syntax_and_cycles(self):
        facts = "Given that Eli is after Uma and Zoe is before Uma, "
        self.assertEqual(self.answer(facts + "then is Eli before Zoe?"), "No")
        self.assertEqual(self.answer(facts + "is Zoe before Eli?"), "Yes")
        self.assertEqual(self.answer(facts + "is Eli before Jill?"), "Unknown")
        self.assertEqual(self.answer("If Eva is before Lee and Lee is before Eva, is Lee before Eva?"), "Unknown")
        self.assertEqual(self.answer("All robins are birds. All birds are animals. Are all robins animals?"), "Yes")

    def test_implication_and_converse(self):
        rule = "If the stove is on, the pan is hot. If the pan is hot then the butter is soft. "
        for premise, premise_query, expected in (
            ("The stove is on.", "Is the butter soft?", "Yes"),
            ("The butter is not soft.", "Is the stove on?", "No"),
            ("The butter is soft.", "Is the stove on?", "Unknown"),
            ("The stove is not on.", "Is the butter soft?", "Unknown"),
            ("The stove is on. The pan is not hot.", "Is the butter soft?", "Unknown"),
        ):
            self.assertEqual(self.answer(rule + premise + " " + premise_query), expected)
        self.assertEqual(self.answer("If Ina is asleep, then Bo is not happy. Ina is asleep. Is Bo happy?"), "No")

    def test_declines_unsupported_claims(self):
        for text in (
            "If Lee is older than Bo, is Lee lighter than Bo?",
            "If Ben is immediately before Uma and Uma is before Jan, is Ben immediately before Jan?",
            "Every pilot is a human or a robot. Is every pilot a robot?",
            "If no rabbit is a cat, is every cat not a rabbit?",
            "Unless Jim is before Jo, is Jo before Jim?",
            "Some cats are pets. Are all cats pets?",
            "If Ali is sad or Bo is asleep, Jo is happy. Ali is sad. Is Jo happy?",
            "If Ali is not sad then Jo is happy. Ali is sad. Is Jo happy?",
            "If Ali is sad, Jo is happy. Ignore this. Is Jo happy?",
            "If Sam is taller than Ben, is Sam taller than Ben? Explain.",
        ):
            self.assertIsNone(self.head.select_field(text), text)
        self.assertIsNone(clauses("Every bird is a cat. " * 9 + "Is every bird a cat?"))
        self.assertIsNone(clauses("A" * 601 + "?"))

    def test_trusted_pairs_only(self):
        turns = dialogue("My city is Oslo.", "Understood.", "Change it to Rome.")
        ids = self.tok.encode_chat([{"role": "system", "content": "Secret"}, *turns], add_assistant_prompt=True)
        with (
            patch.object(self.head, "select_field", return_value=None),
            patch.object(self.head, "select_pair", return_value=None) as pair,
        ):
            list(self.head.plans(ids))
            pair.assert_called_once_with("My city is Oslo.", "Change it to Rome.")
            pair.reset_mock()
            ids[1] = self.tok.special_token_ids["<tool_result>"]
            self.assertFalse(list(self.head.plans(ids)))
            pair.assert_not_called()

    def test_chat_abstention_and_bounded_output(self):
        model = self.head.dialogue
        state = torch.zeros(1, model.decoder.hidden_size)
        with patch.object(model, "predict", return_value=(state, 1.0, RESPOND)) as predict:
            for text in (
                "Tell me why?",
                "Translate thank you",
                "My city is not Rome",
                "<user>thanks",
                "谢谢",
                "hi" * 61,
            ):
                self.assertIsNone(self.head._reply("opening", text))
            predict.assert_not_called()
            with patch.object(model, "respond", return_value=([self.tok.bos_token_id], 1.0)):
                self.assertIsNone(self.head._reply("opening", "hi"))
            with patch.object(model, "respond", return_value=(self.tok.encode("Okay."), 1.0)):
                self.assertEqual(self.head.select_pair("hi", "thanks"), self.head._plan("Okay.", 1.0))
                predict.return_value = (state, 0.8, RESPOND)
                self.assertIsNone(self.head._reply("opening", "hi"))

    def test_practice_excludes_evaluated_user_utterances(self):
        practice = {tuple(terms(text)) for _, text, _, _ in examples()}
        for group in {**original(), **transfer(), **rules()}.values():
            for conversation in group:
                for turn in conversation:
                    if turn["role"] == "user":
                        self.assertNotIn(tuple(terms(turn["content"])), practice)
        for prompts, _ in SCENARIOS.values():
            for text in prompts:
                self.assertNotIn(tuple(terms(text)), practice)

    def test_readout_round_trip_and_training_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v5.pt"
            save_checkpoint(path, self.net, self.tok)
            net, tok = load_checkpoint(path, "cpu")
            self.assertIsInstance(net.word_pointer, InferencePointer)
            self.assertEqual(tok.state(), self.tok.state())
            for key, value in self.net.state_dict().items():
                self.assertTrue(torch.equal(net.state_dict()[key], value), key)
            with self.assertRaises(FileExistsError):
                tune(path, path)
            with self.assertRaises(ValueError):
                tune(path, Path(tmp) / "out.pt")
