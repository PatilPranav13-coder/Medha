"""Tests for source supervision and the held-out comparisons on the unmodified decoder."""
from __future__ import annotations

import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evals import binding_variation as variation
from evals.native_binding import (
    ARMS,
    checked_plan,
    dataset,
    evaluate_once,
    initialize,
    predict,
    rename_specimens,
    score,
    train_arm,
)
from evals.native_evidence import counterfactual
from medha_local_llm.model import load_checkpoint
from medha_local_llm.posttrain import extract, sample_group
from medha_local_llm.preferences import load_splits
from medha_local_llm.source_supervision import field_positions, source_loss, source_positions
from medha_local_llm.train import chat_batch


class SourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name) / "fixtures"
        initialize(cls.root)
        splits = load_splits({s: cls.root / f"{s}.jsonl" for s in ("train", "validation", "test")})
        cls.training = splits["train"][:5]
        cls.held = splits["test"][:5]

    def setUp(self):
        self.model, self.tok = load_checkpoint(self.root / "initial.pt", "cpu")
        self.batch = chat_batch(self.tok, [r.transcript(r.chosen) for r in self.training], 192)

    def test_unordered_value_pairs_never_cross_splits_or_reuse_the_first_study(self):
        seen = set()
        for split, rows in dataset().items():
            groups = set()
            for item in rows:
                data = item["source_metadata"]["evidence"]
                values = tuple(sorted(x for _, x in data["readings"]))
                self.assertGreater(min(values), 12)
                groups.add(values)
            self.assertEqual(len(groups), 72 if split == "train" else 24)
            self.assertFalse(seen & groups)
            seen.update(groups)
        self.assertEqual(len(seen), 120)

    def test_positions_including_absent_and_conflicting_observations(self):
        x = self.batch[0]
        anchors = source_positions(self.training, self.tok, x)
        for row, ids, (query, a, b, c, d) in zip(self.training, x, anchors.tolist(), strict=True):
            self.assertEqual(ids[query].item(), self.tok.encode(row.evidence.target)[-1])
            self.assertEqual(ids[query + 1].item(), self.tok.special_token_ids["<assistant>"])
            for (name, value), key, number in zip(row.evidence.readings, (a, b), (c, d), strict=True):
                if name == row.evidence.target:
                    self.assertLess(key, number)
                    self.assertLess(number, query)
                    self.assertEqual(ids[key].item(), self.tok.encode(name)[-1])
                    self.assertEqual(ids[number].item(), self.tok.encode(str(value))[-1])
                else:
                    self.assertEqual(key, number)
                    self.assertEqual(ids[key].item(), self.tok.special_token_ids["<user>"])

    def test_rejects_held_out_labels_misaligned_tables_and_future_pointers(self):
        x = self.batch[0]
        for rows in (self.held, self.training[::-1],
                     [replace(r, chosen=r.rejected) for r in self.training]):
            with self.assertRaises(ValueError):
                source_positions(rows, self.tok, x)
        positions = source_positions(self.training, self.tok, x)
        for v in (-1, positions[0, 0].item(), x.shape[1]):
            positions[0, 1] = v
            with self.assertRaises(ValueError):
                source_loss(self.model, *self.batch, positions, 0.4)

    def test_causal_auxiliary_gradient_without_serving_state(self):
        model = self.model.eval()
        x, y, keep = self.batch
        pos = source_positions(self.training, self.tok, x)
        keys = set(model.state_dict())
        raw, plain = model(x, y, loss_mask=keep)
        loss = source_loss(model, x, y, keep, pos, 0.4)
        self.assertGreater(loss.item(), plain.item())
        aux = loss - plain
        aux.backward()
        for block in model.blocks[:2]:
            grad = block.attention.q_proj.weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0)
        # Tokens after the query cannot affect the attention target distribution.
        changed = x.clone()
        for i, query in enumerate(pos[:, 0].tolist()):
            changed[i, query + 1:] = self.tok.pad_token_id
        _, plain2 = model(changed, y, loss_mask=keep)
        aux2 = source_loss(model, changed, y, keep, pos, 0.4) - plain2
        torch.testing.assert_close(aux.detach(), aux2.detach())
        self.assertEqual(keys, set(model.state_dict()))
        torch.testing.assert_close(raw, model(x)[0])
        with patch.object(model, "forward", side_effect=RuntimeError("interrupted")), self.assertRaises(RuntimeError):
            source_loss(model, x, y, keep, pos, 0.4)
        for block in model.blocks:
            self.assertFalse(block.attention_norm._forward_hooks)

    def test_generation_uses_only_prompts_and_matches_single_decoding(self):
        answers = predict(self.model, self.tok, self.held)
        blinded = [replace(r, chosen="", rejected="", evidence=None) for r in self.held]
        self.assertEqual(answers, predict(self.model, self.tok, blinded))
        for row, answer in zip(self.held, answers, strict=True):
            packed, _ = sample_group(self.model, self.tok, row, 1, 32, greedy=True)
            self.assertEqual(answer, extract(packed.targets[0, packed.mask[0]].tolist(), self.tok))

    def test_static_guesses_fail_paired_and_same_table_checks(self):
        with patch("evals.native_binding.predict", return_value=['{"status":"conflict"}'] * 15):
            stats = score(self.model, self.tok, self.held, paired=True)
            self.assertEqual((stats["passed"], stats["both"], stats["all_three"], stats["same"]), (1, 0, 0, 5))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                score(self.model, self.tok, self.held[1:], paired=True)
        labels = [r.chosen for r in self.held] + [counterfactual(r).chosen for r in self.held]
        for row in self.held:
            other = rename_specimens(row)
            self.assertNotEqual(other.prompt, row.prompt)
            self.assertEqual(other.evidence.answer(), row.evidence.answer())
        with self.assertRaises(ValueError):
            rename_specimens(self.training[0])
        labels.extend(r.chosen for r in self.held)
        with patch("evals.native_binding.predict", return_value=labels):
            stats = score(self.model, self.tok, self.held, paired=True)
            self.assertEqual((stats["both"], stats["all_three"], stats["tables"]), (5, 1, 1))
            self.assertEqual(stats["both_names"], 5)
            self.assertEqual(stats["read_fields"], {"value": 2, "unit": 2, "sources": 2})

    def test_copy_targets_only_come_from_verified_observations(self):
        x, labels, mask = self.batch
        fields = field_positions(self.training, self.tok, x, labels)
        seen = fields[:, :, 0].ge(0).tolist()
        self.assertEqual(seen, [[True, True], [True, True], [False, False], [False, False], [False, True]])
        for i, record in enumerate(fields.tolist()):
            for prediction, source in record:
                if source >= 0:
                    self.assertFalse(mask[i, source].item())
                    self.assertTrue(mask[i, prediction].item())
                    self.assertEqual(x[i, source], labels[i, prediction])
        bad = labels.clone()
        bad[0, fields[0, 0, 0]] = self.tok.pad_token_id
        with self.assertRaisesRegex(ValueError, "aligned"):
            field_positions(self.training, self.tok, x, bad)

    def test_field_training_rejects_future_and_answer_anchors(self):
        x, labels, _ = self.batch
        fields = field_positions(self.training, self.tok, x, labels)
        pos = source_positions(self.training, self.tok, x)
        for value in (int(fields[0, 0, 0]), int(fields[0, 0, 0]) - 1, -1, x.size(1)):
            edited = fields.clone()
            edited[0, 0, 1] = value
            with self.assertRaises(ValueError):
                source_loss(self.model, *self.batch, pos, 0.4, fields=edited)
        plain = source_loss(self.model, *self.batch, pos, 0.4)
        no_copy = source_loss(self.model, *self.batch, pos, 0.4, fields=torch.full_like(fields, -1))
        torch.testing.assert_close(plain, no_copy)
        full = source_loss(self.model, *self.batch, pos, 0.4, fields=fields)
        (full - plain).backward()
        gradient = self.model.blocks[-1].attention.q_proj.weight.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(), 0)

    def test_hallucinated_measurement_for_missing_specimen_scores_zero(self):
        # A model can supply a valid-looking numeric record when it should abstain.
        # Neither the diagnostic denominators nor the table score should reward it.
        labels = [r.chosen for r in self.held]
        labels[2] = labels[0]
        with patch("evals.native_binding.predict", return_value=labels * 3):
            stats = score(self.model, self.tok, self.held, paired=True)
        self.assertEqual(stats["categories"]["missing"]["passed"], 0)
        self.assertEqual(stats["passed"], 4)
        self.assertEqual(stats["all_three"], 0)
        self.assertEqual(stats["read_fields"], {"value": 2, "unit": 2, "sources": 2})

    def test_varied_training_changes_only_surface_form(self):
        changed = variation.vary_training(self.training, 133)
        self.assertEqual(changed, variation.vary_training(self.training, 133))
        self.assertNotEqual(changed, self.training)
        for original, edited in zip(self.training, changed, strict=True):
            self.assertEqual(original.chosen, edited.chosen)
            self.assertEqual(original.rejected, edited.rejected)
            self.assertEqual(original.group, edited.group)
            self.assertEqual(original.prompt[:-1], edited.prompt[:-1])
            self.assertEqual(original.evidence.answer(), edited.evidence.answer())
            self.assertEqual(edited.prompt[-1]["content"].split("\n", 1)[1], edited.evidence.table())
        with self.assertRaises(ValueError):
            variation.vary_training(self.held, 133)
        with self.assertRaises(ValueError):
            variation.transform(self.training[0], dict.fromkeys(variation.FAMILIAR, "A"), "Invalid")
        names = dict(zip(variation.FAMILIAR, variation.SHORT, strict=True))
        with self.assertRaises(ValueError):
            variation.transform(self.training[0], names, "A\n[3] Added 37 A")

    def test_transfer_distinguishes_label_changes_from_prefix_length(self):
        for variant in ("short", "new_words", "shared_endings", "longer_request"):
            with self.assertRaises(ValueError):
                variation.transfer(self.training, variant)
            for left, right in zip(self.held, variation.transfer(self.held, variant), strict=True):
                self.assertEqual(left.chosen, right.chosen)
                self.assertEqual(left.evidence.answer(), right.evidence.answer())
                intro_equal = left.prompt[-1]["content"].splitlines()[0] == right.prompt[-1]["content"].splitlines()[0]
                self.assertEqual(intro_equal, variant != "longer_request")
                self.assertEqual(left.evidence == right.evidence, variant == "longer_request")

    def test_distinct_study_replays_augmentation_and_requires_both_models(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "study"
            with patch("evals.native_binding.STEPS", 1), patch("builtins.print"):
                initialize(out, varied=True)
                data = load_splits({s: out / f"{s}.jsonl" for s in ("train", "validation", "test")})
                values = set()
                for split, rows in data.items():
                    groups = {tuple(sorted(v for _, v in r.evidence.readings)) for r in rows}
                    self.assertFalse(groups & values)
                    self.assertEqual(len(groups), 72 if split == "train" else 24)
                    self.assertGreater(min(min(pair) for pair in groups), 28)
                    values.update(groups)
                excluded = set(variation.TRANSFER + variation.SHORT + variation.SHARED_ENDINGS)
                for row in variation.vary_training(data["train"], 133):
                    self.assertNotIn(row.evidence.target, excluded)
                    self.assertFalse(excluded.intersection(n for n, _ in row.evidence.readings))
                with self.assertRaises(ValueError):
                    train_arm(out, "control")
                with patch("evals.binding_variation.vary_training", return_value=[]):
                    with self.assertRaisesRegex(ValueError, "augmentation changed"):
                        train_arm(out, "varied")
                train_arm(out, "varied")
                train_arm(out, "fixed")
            with patch("evals.native_binding.score", return_value={"total": 120}):
                reports = evaluate_once(out)
            self.assertEqual(set(reports), {"varied", "fixed"})
            self.assertEqual(len(reports["fixed"]["transfer"]), 4)

    def test_all_frozen_candidates_required_before_scoring(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "study"
            with patch("evals.native_binding.STEPS", 1), patch("builtins.print"):
                initialize(out)
                train_arm(out, "control")
                with self.assertRaises(FileNotFoundError):
                    evaluate_once(out)
                with self.assertRaises(ValueError):
                    train_arm(out, "control")
                train_arm(out, "guided")
                with self.assertRaises(FileNotFoundError):
                    evaluate_once(out)
                train_arm(out, "fields")
            with patch("evals.native_binding.score", return_value={"total": 120}):
                self.assertEqual(set(evaluate_once(out)), set(ARMS))
            with self.assertRaises(FileExistsError):
                evaluate_once(out)
            (out / "test-results.json").unlink()
            (out / "guided.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Candidate"):
                evaluate_once(out)
            (out / "train.jsonl").write_text("", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                checked_plan(out)
