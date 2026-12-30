"""Regression coverage for six-block continuation and independent KV histories."""

from __future__ import annotations

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch

from medha_local_llm import retain_data, train
from medha_local_llm.conversation_pointer import ConversationPointer
from medha_local_llm.cpu_decode import CPUDecoder
from medha_local_llm.model import load_checkpoint, save_checkpoint
from medha_local_llm.nivo_pilot import dialogue
from medha_local_llm.retained_tail import RetainedTail, cues
from medha_local_llm.tests.test_local import fixture
from medha_local_llm.train_core import examples
from medha_local_llm.train_retained import fit_layers, tune, validate_parents


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(5)
        self.net, self.tok = fixture(8)
        self.net.word_pointer = None
        self.tail = self.net.retained = RetainedTail(self.net.blocks, self.tok)
        self.net.eval()
        with torch.no_grad():
            self.net.blocks[-1].attention.out_proj.weight.mul_(8)
        self.ids = torch.tensor([self.tok.encode_chat(dialogue(s), True) for s in ("abc?", "xyz?")])

    def test_scope_transfers_across_names(self):
        ref = cues("Alan is patient. Is Alan patient?")
        self.assertEqual(ref, cues("İpek is kind. Is İpek kind?"))
        self.assertNotEqual(ref, cues("Ali is patient. Is Alan patient?"))

    def test_causal_scope(self):
        tok = self.tok
        lead = [{"role": "system", "content": "abc?"}]
        ids = tok.encode_chat(lead + dialogue("xyz?", "abc?", "abc?", "xyz?", "xyz?"), True)
        slots = [i for i, v in enumerate(ids) if v == tok.special_token_ids["<assistant>"]]
        with patch.object(self.tail.gate, "predict", return_value=[(1.0, 0), (1.0, 1), (0.98, 1)]) as classify:
            result = self.tail.route(torch.tensor([ids]))
            classify.assert_called_once_with([cues(q) for q in ("xyz?", "abc?", "xyz?")])
            self.assertEqual(result[0, slots, 0].tolist(), [False, True, False])
        with patch.object(self.tail.gate, "predict", return_value=[(1.0, 1)]):
            for row in (
                ids[1:],
                [tok.bos_token_id, *ids[slots[0] :]],
                tok.encode_chat(dialogue(""), True),
                [tok.bos_token_id, tok.special_token_ids["<tool_result>"], *ids[slots[0] :]],
            ):
                self.assertFalse(self.tail.route(torch.tensor([row])).any())

    @torch.inference_mode()
    def test_branch_identity_and_caches(self):
        net = self.net
        ids = torch.cat([self.ids, torch.tensor([[75, 80], [71, 77]])], dim=1)
        net.retained = None
        trained = net(ids)[0]
        with patch.object(net, "blocks", torch.nn.ModuleList([*net.blocks[:-6], *self.tail.blocks])):
            old = net(ids)[0]
        net.retained = self.tail
        split = ids.size(1) - 3
        expected = old.clone()
        expected[0, split:] = trained[0, split:]
        self.assertFalse(torch.allclose(trained, old))
        with patch.object(self.tail.gate, "predict", return_value=[(1.0, 1), (1.0, 0)]):
            actual, _, cache = net(self.ids, use_cache=True)
            torch.testing.assert_close(actual, expected[:, : split + 1])
            self.assertEqual(len(cache), 14)
            with self.assertRaisesRegex(ValueError, "prior_tokens"):
                net(ids[:, split + 1 :], past_key_values=cache)
            with self.assertRaises(ValueError):
                net(ids[:, split + 1 :], past_key_values=cache[:8], prior_tokens=self.ids)
            end = net(ids[:, split + 1 :], past_key_values=cache, prior_tokens=self.ids)[0]
            torch.testing.assert_close(end, expected[:, split + 1 :])
            decoder = CPUDecoder(net, 2, ids.size(1))
            for pos in range(split, ids.size(1)):
                torch.testing.assert_close(decoder(ids[:, : pos + 1]), expected[:, pos : pos + 1], rtol=1e-4, atol=1e-5)
            baseline = net.generate(self.ids, 4, top_k=1, use_cache=False)
            prefix = net(self.ids[:, :split], use_cache=True)[2]
            for opts in ({}, {"cache_dtype": torch.float32}, {"prefix_key_values": prefix, "prefix_length": split}):
                self.assertTrue(torch.equal(net.generate(self.ids, 4, top_k=1, **opts), baseline))

    @torch.inference_mode()
    def test_generated_role_cannot_change_choice(self):
        s = self.tok.special_token_ids
        ids = torch.tensor([self.ids[0].tolist() + [s["<user>"], 80, s["<assistant>"]]])
        net = self.net
        net.retained = None
        expected = net(ids)[0]
        net.retained = self.tail
        with patch.object(self.tail.gate, "predict", return_value=[(1.0, 1)]) as decision:
            actual = net(ids, prompt_length=self.ids.size(1))[0]
            decision.assert_called_once_with([cues("abc?")])
            torch.testing.assert_close(actual[:, -1], expected[:, -1])
            decoder = CPUDecoder(net, 1, ids.size(1))
            for n in range(self.ids.size(1), ids.size(1) + 1):
                torch.testing.assert_close(decoder(ids[:, :n])[:, 0], expected[:, n - 1], rtol=1e-4, atol=1e-5)
            self.assertEqual(decision.call_count, 2)

    def test_serialization(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "test.pt"
            save_checkpoint(p, self.net, self.tok)
            restored, _ = load_checkpoint(p, "cpu")
            self.assertEqual(restored.cache_layers, 14)
            self.assertTrue(torch.equal(restored(self.ids)[0], self.net(self.ids)[0]))
            state = torch.load(p, weights_only=True)
            for bad in (2, True, None):
                state["retained_tail_version"] = bad
                torch.save(state, p)
                with self.assertRaisesRegex(ValueError, "retained tail"):
                    load_checkpoint(p, "cpu")
            with self.assertRaises(FileExistsError):
                tune(p, p, p)

    def test_update_and_rehearsal(self):
        data = {
            k: [dialogue(q, "Yes")]
            for k, q in zip(("evidence", "social", "other"), ("abc?", "abe?", "abg?"), strict=True)
        }
        replay = [dialogue("Hi", "Hi")]
        dev = [dialogue("abd?", "Yes")]
        before = {k: v.clone() for k, v in self.net.state_dict().items()}
        report = fit_layers(self.net, self.tok, data, replay, dev, 12, 0.003)
        self.assertLess(min(r["loss"] for r in report["validation"]), report["before"]["loss"])
        changed = {k for k, v in self.net.state_dict().items() if not torch.equal(v, before[k])}
        self.assertTrue(all(k.startswith("blocks.") for k in changed))
        self.assertEqual({int(k.split(".")[1]) for k in changed}, set(range(2, 8)))
        for i in range(2, 8):
            for part in ("attention", "feed_forward"):
                self.assertTrue(any(k.startswith(f"blocks.{i}.{part}.") for k in changed))
        with self.assertRaises(ValueError):
            fit_layers(self.net, self.tok, data, dev, dev, 2, 0.003)

    def test_shared_weights_required(self):
        net, tok = fixture(100)
        net.word_pointer = ConversationPointer(tok)
        stable = deepcopy(net)
        validate_parents(net, tok, stable, tok)
        with torch.no_grad():
            stable.blocks[-1].attention.q_proj.weight.add_(1)
        validate_parents(net, tok, stable, tok)
        with torch.no_grad():
            stable.blocks[0].attention.q_proj.weight.add_(1)
        with self.assertRaisesRegex(ValueError, "Shared"):
            validate_parents(net, tok, stable, tok)
        with self.assertRaisesRegex(ValueError, "unrouted"):
            validate_parents(self.net, tok, stable, tok)

    def test_splits(self):
        groups, legacy, valid = retain_data.practice()
        test = retain_data.flatten({**examples("test"), **retain_data.extended("test")})
        train.check_splits(
            retain_data.flatten(groups) + retain_data.flatten(legacy) + valid + retain_data.scope_data(), test
        )
        self.assertEqual(sum(k.startswith("memory_") for k in legacy), 8)
        self.assertGreaterEqual(len(groups), 11)
        self.assertEqual(retain_data.flatten(legacy), retain_data.flatten(retain_data.replay()))
        variants = retain_data.scope_prompts()
        self.assertEqual(len(variants), 4608)
        from scripts.audit_retention_transfer import probes

        reserved = test + valid + retain_data.flatten(probes())
        self.assertFalse(set(variants).intersection(r[0]["content"] for r in reserved))
