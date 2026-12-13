"""Transformer, neural feature, split and checkpoint tests for the web specialist."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from medha_local_llm.evaluate_web_context import compare, panels
from medha_local_llm.model import MedhaTransformer, TransformerBlock, load_checkpoint
from medha_local_llm.train_web_context import Recipe, fit
from medha_local_llm.web_context import CONTEXT_FORMAT, ContextRequirements, ContextTagger, grams
from medha_local_llm.web_curriculum import curriculum, protected_words
from medha_local_llm.web_requirements import FORMAT, TAGS, WebRequirements, pilot_config, words


class ContextAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(137)
        self.block = TransformerBlock(pilot_config()).eval()
        self.x = torch.randn(2, 6, 48)
        self.mask = torch.ones(2, 6, dtype=torch.bool)

    def test_only_encoder_can_read_later_words(self):
        changed = self.x.clone()
        changed[:, 3:] *= -1
        torch.testing.assert_close(self.block(self.x)[0][:, :3], self.block(changed)[0][:, :3])
        original, cache = self.block(self.x, encoder_mask=self.mask)
        self.assertIsNone(cache)
        self.assertFalse(torch.allclose(original[:, :3], self.block(changed, encoder_mask=self.mask)[0][:, :3]))

    def test_padding_equivalent_to_unpadded_and_zero_gradient(self):
        self.mask[0, 3:] = False
        self.x.requires_grad_()
        result, _ = self.block(self.x, encoder_mask=self.mask)
        short, _ = self.block(self.x[:1, :3], encoder_mask=self.mask[:1, :3])
        torch.testing.assert_close(result[:1, :3], short)
        result[0, :3].sum().backward()
        self.assertEqual(int(self.x.grad[0, 3:].count_nonzero()), 0)
        self.assertEqual(int(self.x.grad[1].count_nonzero()), 0)

    def test_malformed_masks_and_decoder_cache_rejected(self):
        for invalid in (self.mask.float(), self.mask[:, :1], self.mask[0]):
            with self.assertRaisesRegex(ValueError, "boolean encoder mask"):
                self.block(self.x, encoder_mask=invalid)
        _, cache = self.block(self.x, use_cache=True)
        for args in ({"use_cache": True}, {"cache_position": 0}, {"past_key_value": cache}):
            with self.assertRaisesRegex(ValueError, "decoder cache"):
                self.block(self.x, encoder_mask=self.mask, **args)

    def test_new_vocabulary_transfers_by_spelling_and_unknowns_get_different_features(self):
        parent = WebRequirements(
            MedhaTransformer(replace(pilot_config(), vocab_size=322)), ["api", "tasks"], "parent"
        )
        child = ContextTagger(4)
        child.initialize(parent, ["api", "base", "tasks"])
        torch.testing.assert_close(child.embedding.weight[3], parent.model.token_embedding.weight[321])
        for old, new in zip(parent.model.blocks, child.blocks[:2], strict=True):
            for a, b in zip(old.parameters(), new.parameters(), strict=True):
                torch.testing.assert_close(a, b)
        child.eval()
        ids = torch.tensor([[4], [5]])
        table = torch.tensor([grams(w) for w in ("", "api", "base", "tasks", "tasking", "readability")])
        out = child(ids, ids.ne(0), table)
        self.assertFalse(torch.allclose(out[0], out[1]))
        out.square().sum().backward()
        for layer in (
            child.subwords[0].weight,
            child.blocks[0].attention.k_proj.weight,
            child.blocks[2].attention.q_proj.weight,
            child.output.weight,
        ):
            self.assertTrue(torch.isfinite(layer.grad).all())
            self.assertGreater(int(layer.grad.count_nonzero()), 0)


class ContextTrainingTests(unittest.TestCase):
    def test_split_and_annotation_integrity(self):
        rows = curriculum()
        self.assertEqual(len(rows), len({tuple(tokens) for tokens, _ in rows}))
        sets = panels(rows)
        self.assertEqual(len(sets["contrasts"]), 60)
        self.assertEqual(len(sets["confirmation"]), 30)
        for cases in sets.values():
            for _, expected in cases:
                self.assertTrue(set(expected) <= set(TAGS[1:]))
        self.assertTrue(all(len(tokens) == len(y) <= 96 for tokens, y in rows))
        protected = protected_words()
        self.assertTrue({"keep", "skip", "required", "unnecessary", "project", "task"} <= protected)
        # If labels agree after hiding every eligible word, hiding only
        # some of those words cannot introduce a conflicting label.
        masked = {}
        for tokens, labels in rows:
            key = tuple(word if word in protected else None for word in tokens)
            self.assertEqual(masked.setdefault(key, labels), labels)
        reserved = {frozenset(pair) for _, pair in sets["development"]}
        for _, y in rows:
            labels = {TAGS[tag] for tag in y if tag}
            self.assertFalse(any(pair <= labels for pair in reserved))
        with self.assertRaisesRegex(ValueError, "overlaps"):
            panels([(words(sets["fresh"][0][0]), [])])

    def test_spelling_abstains_when_fragments_are_scattered(self):
        # All four trigrams of "well" occur in this vocabulary, spread
        # across distinct words. None is close enough on its own.
        vocabulary = ["bell", "lookup", "welcome"]
        model = ContextTagger(len(vocabulary) + 1)
        planner = ContextRequirements(model, vocabulary, "test")
        for word in ("we", "well", "unrelated", "x" * 25):
            self.assertFalse(any(planner.spelling(word)))
        self.assertTrue(any(planner.spelling("lookups")))
        with torch.no_grad():
            model.output.weight.zero_()
            model.output.bias.zero_()
            model.output.bias[1] = 100
        self.assertEqual(planner.predict("well unrelated", 2), ([], 2))
        self.assertEqual(planner.predict("lookups", 1), (["accounts"], 1))
        with torch.no_grad():
            model.output.bias[1] = float("nan")
        with self.assertRaisesRegex(ValueError, "Invalid planner output"):
            planner.predict("lookup", 1)

    def test_invalid_attention_flag_and_lexicon_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "malformed.pt"
            for lexicon, mode in ((["word"], 1), (["word"], None), (["z", "a"], True), ([], False)):
                torch.save(
                    {"format": CONTEXT_FORMAT, "tags": TAGS, "lexicon": lexicon, "bidirectional": mode}, path
                )
                with self.assertRaisesRegex(ValueError, "vocabulary|attention mode"):
                    WebRequirements.load(path, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_broken_checkpoints_fail_as_planner_validation_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.pt"
            for data in (b"", b"not a checkpoint", b"PK\x03\x04"):
                path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, "Unreadable"):
                    WebRequirements.load(path, hashlib.sha256(data).hexdigest())
            for fmt in (FORMAT, CONTEXT_FORMAT):
                meta = {"format": fmt, "tags": TAGS, "lexicon": ["x"], "bidirectional": True}
                for malformed in (meta, {**meta, "model": {}}):
                    torch.save(malformed, path)
                    with self.assertRaisesRegex(ValueError, "planner weights"):
                        WebRequirements.load(path, hashlib.sha256(path.read_bytes()).hexdigest())
            weights = ContextTagger(2).state_dict()
            weights["embedding.weight"][1, 0] = float("nan")
            torch.save({**meta, "model": weights}, path)
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                WebRequirements.load(path, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_short_matched_training_loads_and_rejects_mismatched_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "parent.pt"
            model = MedhaTransformer(replace(pilot_config(), vocab_size=321))
            torch.save({"format": FORMAT, "tags": TAGS, "lexicon": ["test"], "model": model.state_dict()}, path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            parent = WebRequirements.load(path, digest)
            rows = [(["add", "search"], [0, 3]), (["omit", "search"], [0, 0])]
            for enabled, name in ((True, "context"), (False, "control")):
                meta = fit(parent, rows, root / name, enabled, Recipe(steps=2))
                checkpoint = root / name / "web-requirements.pt"
                restored = WebRequirements.load(checkpoint, meta["checkpoint_sha256"])
                self.assertEqual(restored.model.bidirectional, enabled)
                self.assertEqual(restored.metadata, meta)
                self.assertFalse(meta["production_promotion_eligible"])
                with self.assertRaisesRegex(ValueError, "v1 pilot"):
                    fit(restored, rows, root / "recursive", enabled, Recipe(steps=2))
                self.assertEqual(restored.predict("add search", 2)[1], 2)
                with self.assertRaises(ValueError):
                    restored.predict("add search", 1)
                with self.assertRaises(ValueError):
                    load_checkpoint(checkpoint, "cpu")
                with self.assertRaisesRegex(ValueError, "integrity"):
                    WebRequirements.load(checkpoint, "0" * 64)
            control = root / "control" / "training.json"
            control.write_text(json.dumps({**meta, "bidirectional": True}))
            with self.assertRaisesRegex(ValueError, "attention mode"):
                compare(path, digest, root / "context", root / "control")
            control.write_text(json.dumps({**meta, "final_mean_loss": -1.0}))
            with (
                patch("medha_local_llm.evaluate_web_context.curriculum", return_value=rows),
                patch("medha_local_llm.evaluate_web_context.panels", return_value={}),
            ):
                with self.assertRaisesRegex(ValueError, "disagrees"):
                    compare(path, digest, root / "context", root / "control")
            meta["batch_order_sha256"] = "changed"
            control.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "Unmatched"):
                compare(path, digest, root / "context", root / "control")
