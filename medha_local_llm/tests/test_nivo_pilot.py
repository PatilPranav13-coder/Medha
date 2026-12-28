"""Regression checks for the authored Nivaru training and evaluation splits."""
import unittest
from datetime import date, timedelta

import torch

from medha_local_llm import nivo_pilot, train
from medha_local_llm.tokenizer import ByteBPETokenizer


class PilotTests(unittest.TestCase):
    def test_held_out_prompts_and_numeric_pairs_never_enter_training(self):
        rows, probes = nivo_pilot.fixtures()
        self.assertEqual(len(rows), 921)
        self.assertEqual(sum(map(len, probes.values())), 225)
        self.assertEqual(train.parse_jsonl(nivo_pilot.serialize(rows).decode()), rows)
        training_questions = {row[0]["content"] for row in rows}
        answers = {row[-1]["content"] for row in rows}
        for group, examples in probes.items():
            for example in examples:
                self.assertNotIn(example[0]["content"], training_questions)
                if group.startswith(("equation", "python")):
                    self.assertNotIn(example[-1]["content"], answers)
        for version in (1, 2):
            vocab = ByteBPETokenizer.train(
                (m["content"] for row in rows for m in row), 640, version=version)
            self.assertEqual(vocab.vocab_size, 640)
            self.assertTrue(all(len(vocab.encode_chat(row)) <= 192
                                for examples in probes.values() for row in examples))

    def test_transfer_prompts_are_separate_from_training_and_development(self):
        train_rows, dev = nivo_pilot.fixtures()
        transfer = [row for group in nivo_pilot.transfer_fixtures().values() for row in group]
        self.assertEqual(len(transfer), 142)
        prompts = {str(row[:-1]) for row in train_rows + [r for group in dev.values() for r in group]}
        for row in transfer:
            self.assertNotIn(str(row[:-1]), prompts)

    def test_workspace_prompt_uses_disjoint_dates_and_preserves_supervision(self):
        anchor = date(2027, 1, 1)
        rows, dev = nivo_pilot.fixtures()
        wrapped = nivo_pilot.workspace_rows(rows, anchor, training=True)
        checks = nivo_pilot.workspace_rows(dev["equation"], anchor)
        template = (train.ROOT.parent / "prompts/native-system.md").read_text(encoding="utf-8").strip()
        expected = template.replace("{{CURRENT_DATE}}", "2027-01-01")
        self.assertTrue(all(row[0] == {"role": "system", "content": expected} for row in checks))
        self.assertEqual({row[0]["content"] for row in wrapped}, {
            template.replace("{{CURRENT_DATE}}", (anchor - timedelta(days=i)).isoformat())
            for i in range(1, 15)
        })
        self.assertEqual([row[1:] for row in wrapped], rows)
        self.assertTrue(all(row[0]["role"] == "user" for row in rows))
        self.assertEqual(train.parse_jsonl(nivo_pilot.serialize(wrapped).decode()), wrapped)
        vocab = ByteBPETokenizer.train(
            (m["content"] for row in rows for m in row), 640, version=2)
        for data in (dev, nivo_pilot.transfer_fixtures()):
            for group in data.values():
                for row in nivo_pilot.workspace_rows(group, anchor):
                    self.assertLessEqual(len(vocab.encode_chat(row)), 192)
                    self.assertLessEqual(len(vocab.encode_chat(row[:-1], add_assistant_prompt=True)), 144)
        _, original, mask = train.chat_batch(vocab, rows, 192)
        _, with_dates, new_mask = train.chat_batch(vocab, wrapped, 192)
        self.assertTrue(torch.equal(original[mask], with_dates[new_mask]))

    def test_strict_match_requires_final_eos_and_excludes_prior_turns(self):
        tokenizer = ByteBPETokenizer(version=2)
        row = nivo_pilot.dialogue("a", "earlier", "b", "z")

        class Fixed:
            config = type("Config", (), {"block_size": 64})()
            end = tokenizer.eos_token_id

            def eval(self):
                return self

            def __call__(self, x):
                logits = torch.zeros(1, x.size(1), tokenizer.vocab_size)
                logits[0, -2, ord("z")] = 5
                logits[0, -1, self.end] = 5
                return logits, None

        net = Fixed()
        self.assertEqual(nivo_pilot.score(net, tokenizer, {"test": [row]})["exact"], 1)
        net.end = tokenizer.pad_token_id
        self.assertEqual(nivo_pilot.score(net, tokenizer, {"test": [row]})["exact"], 0)
