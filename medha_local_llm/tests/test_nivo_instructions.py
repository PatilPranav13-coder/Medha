"""Offline checks for multilingual, code and conversation continuation."""
from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from medha_local_llm import instruction_data as data
from medha_local_llm import nivo_instructions as pilot
from medha_local_llm import nivo_numbers as prior
from medha_local_llm import train
from medha_local_llm.model import MedhaTransformer, ModelConfig, load_checkpoint, save_checkpoint
from medha_local_llm.nivo_pilot import dialogue
from medha_local_llm.tokenizer import ByteBPETokenizer
from scripts import audit_nivo_instructions as audit


class SplitTests(unittest.TestCase):
    def test_training_and_validation_are_disjoint(self):
        rows, valid = data.datasets()
        self.assertGreater(len(rows), 20000)
        self.assertGreater(len(valid), 500)
        for split in (rows, valid):
            self.assertEqual(len(split), len({train.prompt_key(row) for row in split}))
        sets = data.test_sets()
        self.assertEqual(len(data.flatten(sets["number_only"])), 160)
        self.assertEqual(len(data.flatten(sets["wording_audit"])), 190)
        self.assertEqual(len(data.flatten(sets["new_code"])), 190)
        self.assertEqual(len(data.flatten(sets["new_dialogue"])), 72)

    def test_second_pass_keeps_validation_and_balances_value_positions(self):
        rows, valid = data.datasets(refine=True)
        self.assertGreater(len(rows), 10000)
        self.assertEqual(valid, data.datasets()[1])
        self.assertEqual(set(data.CHANGES), set(data.LANGUAGES))
        values = tuple(range(10, 23))
        examples = {r[0]["content"]: r[-1]["content"] for r in data.focused([], values)}
        for prompts in data.CHANGES.values():
            self.assertEqual(len(prompts), 6)
            for i, prompt in enumerate(prompts):
                b = values[(3 + i * 11) % len(values)]
                self.assertNotEqual(10, b)
                self.assertEqual(examples[prompt.format(10, b)], str(b) if i < 4 else "10")

    def test_guard_rejects_reserved_values_templates_and_literal_prompts(self):
        valid = [dialogue("Check the validation split.", "ok")]
        cases = ((dialogue("Test 64", "other"), "reserved number"),
                 (dialogue(data.ORIGINAL["Tamil"][0].format(13), "13"), "template"),
                 (data.preferences("test")[0], "overlaps"))
        for row, error in cases:
            with self.assertRaisesRegex(ValueError, error):
                data.validate([row], valid)

    def test_language_targets_include_original_updated_and_bracketed_values(self):
        sets = data.multilingual(prior.UNSEEN, "test")
        self.assertEqual(set(sets), set(data.ORIGINAL))
        self.assertEqual(len(sets), 8)
        for rows in sets.values():
            self.assertEqual(len(rows), 40)
            for i, (a, b) in enumerate(prior.cycle(prior.UNSEEN)):
                answers = [r[-1]["content"] for r in rows[4*i:4*i+4]]
                self.assertEqual(answers, [str(a), str(b), str(a), f"[{a}]"])

    def test_operation_signs_and_operand_order(self):
        probes = data.coding(prior.UNSEEN, "test")
        a, b = prior.UNSEEN[0], prior.UNSEEN[7]
        for i, sign in enumerate(("+", "-")):
            for row in probes["affine"][i*2:i*2+2]:
                answer = f"def solve(x):\n    return x * {a} {sign} {b}\n"
                self.assertEqual(row[-1]["content"], answer)
                self.assertTrue(prior.nivo_transfer.same_program(row[-1]["content"], answer))
        pressure = probes["equation"][1]
        self.assertLess(pressure[0]["content"].index(str(b)), pressure[0]["content"].index(str(a)))
        self.assertEqual(pressure[-1]["content"], f"p = ({a} / {b}) Pa")

    def test_held_pairs_depend_on_history(self):
        for split in ("train", "validation", "test"):
            rows = data.preferences(split)
            for i in range(0, len(rows), 8 if split != "test" else 2):
                first, last = rows[i], rows[i + (4 if split != "test" else 1)]
                self.assertEqual(first[:-2], last[:-2])
                self.assertNotEqual(first[-1], last[-1])
        topics = data.topics("test")
        self.assertEqual(len({row[-2]["content"] for row in topics}), 1)
        self.assertEqual(len({row[-1]["content"] for row in topics}), len(topics))


class HistoryTests(unittest.TestCase):
    def test_swapping_number_order_preserves_the_requested_value(self):
        probes = audit.challenge()
        self.assertEqual(set(audit.SEATS), set(data.LANGUAGES))
        for language in data.LANGUAGES:
            left, right = (probes[k][language][0] for k in ("old_first", "new_first"))
            target = left[-1]["content"]
            self.assertEqual(target, right[-1]["content"])
            self.assertLess(left[0]["content"].index("16"), left[0]["content"].index(target))
            self.assertGreater(right[0]["content"].index("16"), right[0]["content"].index(target))

    def test_generated_history_never_copies_reference_assistant_turn(self):
        vocab = ByteBPETokenizer(version=3)
        net = Mock()
        net.config.block_size = 192
        row = dialogue("a", "reference", "b", "done")
        seen = []

        def generate(tokens, *args, **kwargs):
            seen.append(tokens[0].tolist())
            reply = "different" if len(seen) == 1 else "done"
            return torch.tensor([seen[-1] + vocab.encode(reply) + [vocab.eos_token_id]])

        net.generate.side_effect = generate
        self.assertEqual(audit.play(net, vocab, row), (False, True))
        actual = dialogue("a", "different", "b")
        self.assertEqual(seen[-1], vocab.encode_chat(actual, add_assistant_prompt=True))
        net.generate.side_effect = lambda tokens, *args, **kwargs: tokens
        self.assertEqual(audit.play(net, vocab, row), (False, False))
        net.config.block_size = 1
        net.generate.reset_mock()
        self.assertEqual(audit.play(net, vocab, row), (False, False))
        net.generate.assert_not_called()


class CheckpointTests(unittest.TestCase):
    @patch("torch.cuda.is_available", return_value=False)
    def test_one_step_preserves_decimal_profile_and_validates(self, _cuda):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            source, out = root / "initial.pt", root / "child"
            ordinary = ByteBPETokenizer.train(" choose 12" * 10, 300, version=3)
            vocab = ByteBPETokenizer.from_state({**ordinary.state(), "digit_bytes": True})
            net = MedhaTransformer(ModelConfig(vocab.vocab_size, n_embed=16, n_heads=4, n_layers=1, block_size=64))
            save_checkpoint(source, net, ordinary)
            with self.assertRaisesRegex(ValueError, "decimal"):
                pilot.continue_pilot(source, out, steps=1, rate=0.0005)
            save_checkpoint(source, net, vocab)
            original = prior.nivo_transfer.digest(source)
            training = [dialogue("Use 12", "12")]
            valid = [dialogue("Use 23", "23")]
            with patch.object(data, "datasets", return_value=(training, valid)):
                report = pilot.continue_pilot(source, out, steps=1, rate=0.0005)
                with self.assertRaises(FileExistsError):
                    pilot.continue_pilot(source, out, steps=1, rate=0.0005)
            self.assertEqual(original, prior.nivo_transfer.digest(source))
            self.assertEqual([v["step"] for v in report["training"]["validation"]], [0, 1])
            path = out / "nivo-instructions.pt"
            child, restored = load_checkpoint(path, "cpu")
            self.assertEqual(restored.state(), vocab.state())
            self.assertFalse(torch.equal(net.token_embedding.weight, child.token_embedding.weight))
            scores = prior.evaluate(path, suites={"fixture": {"scalar": valid}})
            self.assertEqual(scores["sets"]["fixture"]["total"], 1)
            self.assertIn("passed_python_probes", scores["sets"]["fixture"]["groups"]["scalar"])
