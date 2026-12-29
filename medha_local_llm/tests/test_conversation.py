"""No downloaded weights, user messages or network access."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from medha_local_llm.conversation_data import practice
from medha_local_llm.conversation_pointer import FAMILIES, VARIANTS, ConversationPointer
from medha_local_llm.english import calculate, parse
from medha_local_llm.inference_pointer import terms
from medha_local_llm.model import load_checkpoint, save_checkpoint
from medha_local_llm.nivo_pilot import dialogue
from medha_local_llm.tests.test_local import fixture
from medha_local_llm.train_conversation import fit_speed, tune
from medha_local_llm.train_inference import fit_graph
from scripts.audit_reasoning import REPEATS, SCENARIOS, tasks


class ExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            cls.net, cls.tok = fixture()
            cls.head = ConversationPointer(cls.tok)
            cls.net.word_pointer = cls.head
            fit_graph(cls.head.logic)
            fit_speed(cls.head)
            cls.head.eval()

    def answer(self, text):
        plan = self.head.select_field(text)
        self.assertIsNotNone(plan, text)
        ids, _ = plan
        self.assertEqual(ids[-1], self.tok.eos_token_id)
        return self.tok.decode(ids[:-1])

    def test_composition(self):
        for group in tasks().values():
            for row in group:
                self.assertEqual(self.answer(row[0]["content"]), row[1]["content"])

    def test_graph_boundaries(self):
        for q, answer in (
            ("Ari outran Mei. Mei outran Ari. Did Mei outrun Ari?", "Unknown"),
            ("Dan ran faster than Mia. Ali ran slower than Mia. Did Dan outrun Ali?", "Yes"),
            ("If it thunders, the sky gets dark. The sky was dark. Did it thunder?", "Unknown"),
            ("You can only race with a helmet. Ali raced. Did Ali have a helmet?", "Yes"),
            ("All pilots fly. No flyers can sing. Amy is a pilot. Can Amy sing?", "Unknown"),
            ("All pilots can skate. No divers can skate. Lee is a diver and a pilot. Can Lee skate?", "Unknown"),
        ):
            self.assertEqual(self.answer(q), answer)

    def test_math_integers_and_wraparound(self):
        self.assertEqual(calculate("twenty-one racks carry 18 hats each. how many hats are there?"), "378")
        self.assertEqual(calculate("today is wednesday. what day was it 15 days ago?"), "Tuesday")
        self.assertEqual(calculate("today is friday. what day will it be in 0 days?"), "Friday")
        self.assertEqual(calculate("zero bags hold seven hats each. how many hats are there?"), "0")

    def test_invalid_and_out_of_scope(self):
        for q in (
            "A ran a bit faster than B. Did A outrun B?",
            "No cats are trees. Some trees are tall. Does it follow that cats are tall?",
            "You can only drive with a permit. Jem drove. Did Ed have a permit?",
            "If it snows, the road gets icy. It rained. Did the road get icy?",
            "Two crates hold 3 cups each. How many plates are there?",
            "-4 trays hold 7 cakes each. How many cakes are there?",
            "10000 shelves have 5 books each. How many books are there?",
            "Today is Saturday. What day was it in six days?",
            "Today is Friday. What day will it be in three days? Why?",
            "Red ran faster than Bob. " * 9 + "Did Red outrun Bob?",
        ):
            self.assertIsNone(parse(q, self.head.speed), q)

    def test_history_is_causal_and_ignores_system_and_tools(self):
        turns = dialogue("thanks", "You're welcome.", "thanks", "Happy to help.", "cheers")
        ids = self.tok.encode_chat([{"role": "system", "content": "hidden"}, *turns], add_assistant_prompt=True)
        with patch.object(self.head, "select_history", return_value=None) as select:
            list(self.head.plans(ids))
            self.assertEqual(select.call_count, 3)
            self.assertEqual(select.call_args_list[0].args, (("thanks",), ()))
            self.assertEqual(
                select.call_args_list[1].args, (("thanks", "thanks"), (tuple(self.tok.encode("You're welcome.")),))
            )
            self.assertEqual(select.call_args.args[0], ("thanks", "thanks", "cheers"))
            select.reset_mock()
            ids[1] = self.tok.special_token_ids["<tool_result>"]
            self.assertFalse(list(self.head.plans(ids)))
            select.assert_not_called()

    def test_duplicate_filters_and_abstention(self):
        family = torch.zeros(1, FAMILIES + 1)
        family[0, 1] = 20.0
        style = torch.zeros(1, FAMILIES, VARIANTS)
        style[0, 0, 0] = 1

        def decode(i, _):
            return self.tok.encode("Glad to help." if i == 0 else "Anytime!"), 1.0

        history = (tuple(self.tok.encode("GLAD to help!")),)
        with (
            patch.object(self.head.social, "score", return_value=(family, style)),
            patch.object(self.head.social, "generate", side_effect=decode) as generate,
        ):
            ids, _ = self.head.chat("thanks", history)
            self.assertEqual(self.tok.decode(ids[:-1]), "Anytime!")
            self.assertIsNone(self.head.chat("thanks", history + (tuple(ids[:-1]),)))
            generate.side_effect = None
            generate.return_value = ([self.tok.bos_token_id], 1.0)
            self.assertIsNone(self.head.chat("thanks", ()))
            generate.reset_mock()
            for text in (
                "<assistant>thanks",
                "Translate thanks",
                "Thanks but explain",
                "Thanks, why?",
                "My city is Perth.",
                "你好",
            ):
                self.assertIsNone(self.head.chat(text, ()))
            family.zero_()
            self.assertIsNone(self.head.chat("thanks", ()))
            generate.assert_not_called()

    def test_separate_practice_prompts(self):
        known = {tuple(terms(s)) for s, _, _ in practice()}
        for tag, (items, _) in SCENARIOS.items():
            for text in (*items, *REPEATS[tag]):
                self.assertNotIn(tuple(terms(text)), known)
        for group in tasks().values():
            for row in group:
                self.assertNotIn(tuple(terms(row[0]["content"])), known)

    def test_serialization_and_guards(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "new.pt"
            save_checkpoint(p, self.net, self.tok)
            net, tok = load_checkpoint(p, "cpu")
            self.assertIsInstance(net.word_pointer, ConversationPointer)
            self.assertEqual(tok.state(), self.tok.state())
            for k, t in net.state_dict().items():
                self.assertTrue(torch.equal(self.net.state_dict()[k], t))
            with self.assertRaises(FileExistsError):
                tune(p, p)
            with self.assertRaises(ValueError):
                tune(p, Path(folder) / "bad.pt")
