"""Local regression checks for the Nivaru v3 continuation and supervised projection."""
import hashlib
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path
from unittest.mock import patch

import torch

from medha_local_llm import coding_pilot, nivo_pilot, nivo_transfer, train
from medha_local_llm.model import MedhaTransformer, ModelConfig, load_checkpoint, save_checkpoint
from medha_local_llm.numeric_copy import aligned_loss, decimal_ids
from medha_local_llm.tokenizer import ByteBPETokenizer


class SupervisedProjectionTests(unittest.TestCase):
    def setUp(self):
        self.model = MedhaTransformer(ModelConfig(300, block_size=16, n_embed=16, n_layers=2, n_heads=4, dropout=0))
        self.x = torch.tensor([[21, 23, 54, 25, 209], [19, 17, 35, 83, 3]])
        self.y = torch.tensor([[-100, -100, 41, 12, -100], [-100, 23, 2, -100, -100]])

    def test_projection_preserves_scored_logits_loss_and_prompt_gradients(self):
        full, base = self.model(self.x, self.y)
        base.backward()
        expected = [p.grad.clone() for p in self.model.parameters()]
        self.model.zero_grad(set_to_none=True)
        scored, loss = self.model(self.x, self.y, supervised_only=True)
        self.assertEqual(tuple(scored.shape), (4, 300))
        torch.testing.assert_close(full[self.y != -100], scored)
        torch.testing.assert_close(base, loss)
        loss.backward()
        for original, p in zip(expected, self.model.parameters(), strict=True):
            torch.testing.assert_close(original, p.grad, rtol=1e-4, atol=1e-6)

    def test_projection_rejects_ambiguous_input_and_cached_generation(self):
        for targets in (None, self.y[:, :-1], torch.full_like(self.y, -100)):
            with self.assertRaises(ValueError):
                self.model(self.x, targets, supervised_only=True)
        with self.assertRaisesRegex(ValueError, "cached"):
            self.model(self.x, self.y, use_cache=True, supervised_only=True)

    def test_alignment_still_uses_prompt_hidden_states(self):
        vocab = ByteBPETokenizer()
        mask = decimal_ids(vocab, torch.device("cpu"))
        x, y, keep = train.chat_batch(vocab, [nivo_pilot.dialogue("42", "42")], 16)
        y.masked_fill_(~keep, -100)
        original = aligned_loss(self.model, x, y, vocab, mask, 0.1)
        compact = aligned_loss(self.model, x, y, vocab, mask, 0.1, supervised_only=True)
        torch.testing.assert_close(original, compact)
        self.assertFalse(self.model.blocks[-1].attention_norm._forward_hooks)


class NivoContinuationTests(unittest.TestCase):
    def test_reserved_outputs_and_original_prompts_are_excluded(self):
        training, additional = nivo_transfer.examples()
        self.assertEqual(len(training), 4475)
        self.assertEqual({k: len(v) for k, v in additional.items()},
                         {"python": 36, "affine": 51, "equation": 204, "reversed_equation": 68})
        self.assertEqual(train.parse_jsonl(nivo_pilot.serialize(training).decode()), training)
        targets = {row[-1]["content"] for row in training}
        for tasks in additional.values():
            self.assertTrue(targets.isdisjoint(row[-1]["content"] for row in tasks))
        for task in coding_pilot.tasks()[1]:
            self.assertNotIn(task.answer, targets)
        duplicate = coding_pilot.NEW_PHRASING.replace("{operation}", "{op}").replace("{value}", "{n}")
        with patch.object(nivo_transfer, "PYTHON_TEST", (duplicate,)):
            with self.assertRaisesRegex(ValueError, "overlap"):
                nivo_transfer.examples()

    def test_refinement_keeps_probes_and_skips_reserved_answers(self):
        base, original = nivo_transfer.examples()
        refined, additional = nivo_transfer.examples(refine=True)
        self.assertEqual(len(refined), 6141)
        self.assertEqual(original, additional)
        self.assertTrue(set(nivo_pilot.serialize(base).splitlines()) <= set(nivo_pilot.serialize(refined).splitlines()))
        targets = {row[-1]["content"] for row in refined}
        for batch in (*additional.values(), *nivo_transfer.scenarios().values()):
            self.assertTrue(targets.isdisjoint(row[-1]["content"] for row in batch))

    def test_scenarios_are_new_questions_about_reserved_values(self):
        sets = nivo_transfer.probe_sets()
        original = sets["additional"]
        prompts = {row[0]["content"] for row in nivo_transfer.examples()[0]}
        for name in ("development", "transfer", "additional"):
            prompts.update(row[0]["content"] for group in sets[name].values() for row in group)
        self.assertEqual(sum(map(len, sets["scenarios"].values())), 22)
        for group, rows in sets["scenarios"].items():
            answers = {row[-1]["content"] for row in original[group]}
            for row in rows:
                self.assertIn(row[-1]["content"], answers)
                self.assertNotIn(row[0]["content"], prompts)

    def test_reversing_measurements_preserves_the_dividend_and_units(self):
        _, extra = nivo_transfer.examples()
        pressure = next(row for row in extra["reversed_equation"] if "area 2 m² and force 1 N" in row[0]["content"])
        self.assertEqual(pressure[1]["content"], "p = (1 / 2) Pa")
        speed = next(row for row in extra["reversed_equation"] if "time 2 s and distance 1 m" in row[0]["content"])
        self.assertEqual(speed[1]["content"], "v = (1 / 2) m/s")

    def test_ast_comparison_never_executes_answers_or_accepts_extra_statements(self):
        answer = "def solve(x):\n    return x * 3 + 2\n"
        self.assertTrue(nivo_transfer.same_program("def solve(x): return (x*3)+2", answer))
        self.assertTrue(nivo_transfer.same_program("def solve(x): return 2 + 3*x", answer))
        self.assertFalse(nivo_transfer.same_program("bad", "bad"))
        for code in ("def solve(", "def solve(x): return helper(x)", "def solve(x): return x * (3 + 2)", answer + "print('extra')",
                     "@decorate\n" + answer, answer + "#" * 512, "\0"):
            self.assertFalse(nivo_transfer.same_program(code, answer))

    @patch("torch.cuda.is_available", return_value=False)
    def test_one_step_protects_checkpoint_and_keeps_token_ids(self, _cuda):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            source = Path(directory) / "pilot.pt"
            output = Path(directory) / "child"
            vocab = ByteBPETokenizer.train(" in Python 1 2" * 4, 300)
            net = MedhaTransformer(ModelConfig(vocab.vocab_size, n_embed=16, n_layers=1, n_heads=4, block_size=256))
            save_checkpoint(source, net, vocab)
            sha = hashlib.sha256(source.read_bytes()).hexdigest()
            report = nivo_transfer.continue_pilot(source, output, 1, 0.0006)
            child, restored = load_checkpoint(output / "nivo-transfer.pt", "cpu")
            self.assertEqual(sha, report["training"]["warm_start_sha256"])
            self.assertEqual(nivo_transfer.digest(source), sha)
            self.assertEqual(vocab.state(), restored.state())
            self.assertTrue(report["training"]["supervised_only"])
            self.assertFalse(torch.equal(child.token_embedding.weight, net.token_embedding.weight))
            # The compact prompt must be used on both paths, with a fresh evaluation date.
            anchor = date(2026, 12, 27)
            example = nivo_pilot.dialogue("sample", "reply")
            out = Path(directory) / "workspace"
            with patch.object(nivo_transfer, "examples", return_value=([example], {})):
                paired = nivo_transfer.continue_pilot(
                    source, out, 1, 0.0006, workspace_date=anchor, batch_seed=42,
                )
            self.assertEqual(paired["training"]["batch_seed"], 42)
            self.assertEqual((out / "train.jsonl").read_bytes(), nivo_pilot.serialize(
                nivo_pilot.workspace_rows([example], anchor, training=True)))
            with patch.object(nivo_transfer, "probe_sets", return_value={"tiny": {"probe": [example]}}):
                result = nivo_transfer.evaluate(out / "nivo-transfer.pt", workspace_date=anchor, generate=False)
            expected = nivo_pilot.serialize(nivo_pilot.workspace_rows([example], anchor))
            self.assertEqual(result["sets"]["tiny"]["sha256"], hashlib.sha256(expected).hexdigest())
            self.assertEqual(result["workspace_date"], anchor.isoformat())
            with self.assertRaises(FileExistsError):
                nivo_transfer.continue_pilot(source, output, 1, 0.0006)
