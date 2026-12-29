"""Numerical and isolation contracts for the native training interface."""
from __future__ import annotations

import unittest

import torch
from torch.nn import functional as F

try:
    from medha_local_llm.model import MedhaTransformer, ModelConfig
except ModuleNotFoundError:
    from model import MedhaTransformer, ModelConfig


class TrainingMaskTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(193)
        self.config = ModelConfig(
            vocab_size=32, block_size=13, n_embed=32, n_heads=4,
            n_kv_heads=2, n_layers=2, dropout=0.0,
        )
        self.model = MedhaTransformer(self.config)
        self.tokens = torch.tensor([[1, 3, 5, 7, 9, 11], [2, 4, 6, 8, 10, 12]])
        self.targets = self.tokens + 1

    def test_targets_exclude_prompts_and_ignore_custom_labels(self) -> None:
        targets = self.targets.clone()
        targets[0, 1] = -7
        mask = torch.tensor([[0, 1, 1, 1, 0, 1], [0, 0, 0, 1, 1, 1]], dtype=torch.float32)
        selected = mask.bool() & (targets != -7)
        logits, loss = self.model(self.tokens, targets, loss_mask=mask, ignore_index=-7)
        torch.testing.assert_close(loss, F.cross_entropy(logits[selected], targets[selected]))
        logits.retain_grad()
        loss.backward()
        self.assertEqual(torch.count_nonzero(logits.grad[~selected]).item(), 0)
        self.assertTrue((logits.grad[selected].abs().sum(-1) > 0).all())
        # Masking must not mutate caller data or make invalid ignored labels scorable.
        changed = targets.masked_fill(~selected, 1000)
        _, alternative = self.model(self.tokens, changed, loss_mask=selected)
        torch.testing.assert_close(loss, alternative)
        self.assertEqual(targets[0, 1].item(), -7)

    def test_project_only_effective_targets_across_document_boundaries(self) -> None:
        documents = torch.tensor([[1, 1, 2, 2, 1, 1, 3], [8, 8, 8, 8, 9, 9, 9]])
        targets = self.targets.clone()
        targets[1, 1] = -7
        mask = torch.ones_like(targets, dtype=torch.bool)
        mask[0, 0] = False
        selected = mask & targets.ne(-7) & documents[:, 1:].eq(documents[:, :-1])
        args = dict(loss_mask=mask, document_ids=documents, ignore_index=-7)
        full, loss = self.model(self.tokens, targets, **args)
        compact, compact_loss = self.model(self.tokens, targets, supervised_only=True, **args)
        torch.testing.assert_close(compact, full[selected])
        torch.testing.assert_close(compact_loss, loss)
        params = tuple(self.model.parameters())
        for left, right in zip(torch.autograd.grad(loss, params), torch.autograd.grad(compact_loss, params)):
            torch.testing.assert_close(left, right)

    def test_packed_attention_matches_separate_sequences_including_repeated_labels(self) -> None:
        ids = torch.tensor([[1, 1, 2, 2, 1, 1, 3], [8, 8, 8, 8, 9, 9, 9]])
        logits, loss = self.model(self.tokens, self.targets, document_ids=ids)
        for row, start, end in ((0, 0, 2), (0, 2, 4), (0, 4, 6), (1, 0, 4), (1, 4, 6)):
            separate, _ = self.model(self.tokens[row:row + 1, start:end])
            torch.testing.assert_close(logits[row:row + 1, start:end], separate, atol=1e-6, rtol=1e-5)
        valid = ids[:, 1:] == ids[:, :-1]
        torch.testing.assert_close(loss, F.cross_entropy(logits[valid], self.targets[valid]))
        revised = self.tokens.clone()
        revised[:, :2] = 23
        revised[:, -1] = 22
        other, _ = self.model(revised, document_ids=ids[:, :-1])
        # Earlier documents and future tokens cannot affect this response.
        torch.testing.assert_close(logits[0, 2:-1], other[0, 2:-1], rtol=0, atol=0)

    def test_checkpointed_gradient_and_loss_match_only_selected_document(self) -> None:
        ids = torch.tensor([[0, 0, 0, 1, 1, 1, 1]], dtype=torch.int32)
        selected = torch.tensor([[False, False, True, True, True, True]])
        x, y = self.tokens[:1], self.targets[:1]
        self.model.gradient_checkpointing = True
        _, packed = self.model(x, y, document_ids=ids, loss_mask=selected)
        packed.backward()
        gradients = [p.grad.clone() for p in self.model.parameters()]
        self.model.zero_grad(set_to_none=True)
        self.model.gradient_checkpointing = False
        _, separate = self.model(x[:, 3:], y[:, 3:])
        separate.backward()
        torch.testing.assert_close(packed, separate)
        for grad, parameter in zip(gradients, self.model.parameters(), strict=True):
            torch.testing.assert_close(grad, parameter.grad, atol=2e-6, rtol=1e-5)

    def test_mask_validation_fails_before_training(self) -> None:
        valid = torch.ones_like(self.tokens)
        for invalid in (valid[:, :-1], valid + 1, -valid, valid * float("nan"),
                        valid * 0.5, valid * 0, valid.to(torch.complex64)):
            with self.subTest(mask=invalid), self.assertRaises(ValueError):
                self.model(self.tokens, self.targets, loss_mask=invalid)
        for index in (True, 0.0, 2**63):
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.model(self.tokens, self.targets, ignore_index=index)
        for target in (self.targets.float(), self.targets[:, :-1], valid * -100,
                       valid * -1, valid * self.config.vocab_size):
            with self.subTest(target=target), self.assertRaises(ValueError):
                self.model(self.tokens, target)
        with self.assertRaisesRegex(ValueError, "requires targets"):
            self.model(self.tokens, loss_mask=valid)

    def test_incomplete_or_cached_document_layout_is_rejected(self) -> None:
        ids = torch.zeros((2, 7), dtype=torch.long)
        for invalid in (ids[:, :-1], ids[:1], ids.bool(), ids.float(), torch.arange(7).expand(2, 7)):
            with self.subTest(ids=invalid), self.assertRaises(ValueError):
                self.model(self.tokens, self.targets, document_ids=invalid)
        _, _, cache = self.model(self.tokens, use_cache=True)
        for kwargs in ({"use_cache": True}, {"cache_position": 0}, {"past_key_values": cache}):
            with self.subTest(operation=list(kwargs)), self.assertRaisesRegex(ValueError, "KV cache"):
                self.model(self.tokens, document_ids=ids[:, :-1], **kwargs)

    def test_rotary_tables_match_direct_angles_and_are_shared_and_bounded(self) -> None:
        cache = self.model.rotary_cache
        for block in self.model.blocks:
            self.assertIs(block.attention.rotary_cache, cache)
        keys = set(self.model.state_dict())
        with torch.inference_mode():
            self.model(self.tokens)
        query = torch.empty(2, 4, 4, self.config.head_dim)
        cos, sin = cache.get(query, 2)
        freq = 1 / (self.config.rotary_base ** (torch.arange(0, 8, 2).float() / 8))
        angles = torch.outer(torch.arange(2, 6).float(), freq).repeat(1, 2)
        torch.testing.assert_close(cos[0, 0], angles.cos())
        torch.testing.assert_close(sin[0, 0], angles.sin())
        self.model(self.tokens)[0].sum().backward()
        again = cache.get(query, 2)
        self.assertEqual((cos.data_ptr(), sin.data_ptr()), tuple(t.data_ptr() for t in again))
        last, _ = cache.get(query, 9)
        self.assertLessEqual(last.untyped_storage().nbytes(), 13 * 8 * last.element_size())
        with self.assertRaises(ValueError):
            cache.get(query, 10)
        with self.assertRaises(ValueError):
            cache.get(query, -1)
        self.assertEqual(set(self.model.state_dict()), keys)
        self.assertFalse(any("rotary" in key for key in keys))

    def test_rotary_precision_and_device_changes_replace_cached_tables(self) -> None:
        cache = self.model.rotary_cache
        q = torch.zeros((1, 4, 3, 8))
        original = cache.get(q, 1)
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            new = cache.get(q.to(dtype), 1)
            for table, reference in zip(new, original, strict=True):
                torch.testing.assert_close(table, reference.to(dtype), atol=0, rtol=0)
        self.assertEqual(cache.get(q.to("meta"), 1)[0].device.type, "meta")
        torch.testing.assert_close(cache.get(q, 1)[0], original[0])
