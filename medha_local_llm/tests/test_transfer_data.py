"""Keep the failed set frozen and check what the transfer experiment can learn from."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import unittest

from medha_local_llm import instruction_data as old, nivo_instructions, nivo_numbers as prior
from medha_local_llm import remember, train, transfer_cases, transfer_data
from medha_local_llm.nivo_pilot import dialogue, serialize


class TransferTests(unittest.TestCase):
    def test_previous_release_cases_are_unchanged(self):
        # Hash the serialized examples from the parent draft's probe.py, including order.
        for rows, sha in (
            (transfer_cases.programs()["lists"], "ddcef1e1ff5b5ba260ce1de45dfdfab554cadf97b2c1ac7435aa3d2074f489e5"),
            (transfer_cases.previous_dialogues(), "eeeecd0dd57d6b83a256012071b0751886a80aaca8ca5607d338b8c66b3f3f94"),
        ):
            self.assertEqual(hashlib.sha256(serialize(rows)).hexdigest(), sha)

    def test_programs_preserve_sign_operation_and_strict_boundary(self):
        groups = transfer_cases.programs()
        self.assertEqual({len(g) for g in groups.values()}, {40})
        for index, rows in enumerate(zip(*groups.values(), strict=True)):
            a = prior.UNSEEN[index // 4]
            sym = "<" if index % 4 < 2 else ">"
            term = "x" if index % 2 else "1"
            code = f"def solve(xs):\n    return sum({term} for x in xs if x {sym} {a})\n"
            for row in rows:
                self.assertEqual(row[-1]["content"], code)
            self.assertFalse(prior.same_list_ast(code.replace(sym, sym + "="), code))

    def test_all_new_training_rules_are_paired(self):
        rows = transfer_data.lists((17,))
        for op, expected in (("count", "sum(1"), ("sum", "sum(x"), ("keep", "[x "), ("square", "[x * x")):
            for direction, symbol in (("higher", ">"), ("lower", "<")):
                matching = [r for r in rows if op in r[0]["content"] and direction in r[0]["content"]]
                self.assertTrue(matching)
                for row in matching:
                    self.assertIn(expected, row[-1]["content"])
                    self.assertIn(f"if x {symbol} 17", row[-1]["content"])

    def test_equation_inputs_swap_without_reversing_division(self):
        groups = transfer_cases.equations()
        for left, right in zip(groups["direct"], groups["reversed"], strict=True):
            self.assertEqual(left[-1], right[-1])
            operands = re.findall(r"\d{2}", left[-1]["content"])
            self.assertEqual(operands, re.findall(r"\d{2}", left[0]["content"]))
            self.assertEqual(operands[::-1], re.findall(r"\d{2}", right[0]["content"]))
        self.assertEqual(groups["reversed"][1][-1]["content"], "p = (16 / 34) Pa")
        self.assertEqual(groups["reversed"][2][-1]["content"], "v = (16 / 34) m/s")
        fit = transfer_data.substitutions(tuple(range(10, 82)))
        self.assertTrue(all(a[-1] == b[-1] and a[0] != b[0] for a, b in zip(fit[::2], fit[1::2], strict=True)))

    def test_dialogue_requires_history_and_holds_out_pairs(self):
        seen = set()
        for split in ("train", "validation", "test"):
            groups = remember.conversations(split)
            self.assertEqual(set(groups), set(old.LANGUAGES))
            pairs = set()
            for rows in groups.values():
                for row in rows:
                    a, b = (next(n for n in remember.NAMES if n in row[k]["content"]) for k in (0, 2))
                    self.assertNotEqual(a, b)
                    self.assertIn(row[-1]["content"], (a, b))
                    pairs.add((a, b))
                if split == "test":
                    for a, b in zip(rows[::2], rows[1::2], strict=True):
                        self.assertEqual(a[:-2], b[:-2])
                        self.assertNotEqual(a[-1], b[-1])
            self.assertFalse(pairs.intersection(seen))
            seen.update(pairs)

    def test_new_spellings_are_outside_the_practised_name_set(self):
        groups = remember.conversations("new_names")
        self.assertEqual(set(groups), set(old.LANGUAGES))
        for rows in groups.values():
            targets = {row[-1]["content"] for row in rows}
            self.assertEqual(len(targets), 4)
            self.assertFalse(targets.intersection(remember.NAMES))

    def test_followup_needs_the_topic_in_every_language(self):
        groups = remember.tutoring("test")
        self.assertEqual(set(groups), set(old.LANGUAGES))
        for a, b in groups.values():
            self.assertNotEqual(a[0], b[0])
            self.assertEqual(a[2], b[2])
            self.assertNotEqual(a[3], b[3])

    def test_corpus_partition_and_prefix_protection(self):
        rows, valid = transfer_data.datasets()
        self.assertEqual(len(rows), len({train.prompt_key(r) for r in rows}))
        self.assertEqual(len(valid), 1026)
        for builder in (remember.conversations, remember.tutoring):
            train.check_splits(rows + valid, old.flatten(builder("test")))
        example = remember.conversations("test")["Arabic"][0]
        with self.assertRaisesRegex(ValueError, "supervised prompt"):
            transfer_data.validate([example[:2]], valid)

    def test_never_fit_the_forty_templates_with_new_constants(self):
        row = transfer_cases.programs()["lists"][0]
        modified = dialogue(row[0]["content"].replace("16", "17"), "placeholder")
        with self.assertRaisesRegex(ValueError, "template"):
            transfer_data.validate([modified], [dialogue("held out", "yes")])

    def test_recipes_are_mutually_exclusive_before_reading_weights(self):
        with self.assertRaisesRegex(ValueError, "one continuation"):
            nivo_instructions.continue_pilot(Path("missing.pt"), Path("unused"),
                                             steps=1, rate=0.0004, refine=True, transfer=True)


class CompleteTurnsTests(unittest.TestCase):
    def test_every_response_can_end_and_context_is_preserved(self):
        from medha_local_llm.tokenizer import ByteBPETokenizer

        first = dialogue("Hello", "Hi", "Remember Lee", "Okay", "Which name?", "Lee")
        second = dialogue("Hello", "Hi", "Why?", "A greeting")
        rows = transfer_data.complete_turns([first, second])
        self.assertEqual(rows, [first[:2], first[:4], first, second])
        tok = ByteBPETokenizer(version=3)
        for (ids, mask), row in zip(tok.encode_training_chats(rows), rows, strict=True):
            self.assertTrue(mask[-1])
            self.assertEqual(ids[-1], tok.eos_token_id)
            self.assertEqual(ids.count(tok.eos_token_id), 1)
            self.assertEqual(ids, tok.encode_chat(row))

    def test_ambiguous_intermediate_reply_is_rejected(self):
        left = dialogue("q", "a", "another", "yes")
        right = dialogue("q", "b", "last", "no")
        with self.assertRaisesRegex(ValueError, "Conflicting answers"):
            transfer_data.complete_turns([left, right])

    def test_refresher_keeps_validation_and_every_intermediate_target(self):
        rows, valid = transfer_data.dialogue_datasets()
        self.assertEqual(valid, transfer_data.datasets()[1])
        self.assertEqual(rows, transfer_data.complete_turns(rows))
        training = {train.prompt_key(row) for row in rows}
        for row in remember.additional_practice():
            self.assertIn(train.prompt_key(row), training)
