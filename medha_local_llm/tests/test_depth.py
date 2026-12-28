"""Regression tests for depth expansion, batched evaluation and safe neural word retrieval."""
from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from medha_local_llm import deepen, depth_tune, instruction_data, recall_data, remember
from medha_local_llm.model import MedhaTransformer, ModelConfig, load_checkpoint, save_checkpoint
from medha_local_llm.nivo_pilot import dialogue, serialize
from medha_local_llm.tokenizer import ByteBPETokenizer
from medha_local_llm.word_pointer import WordPointer, features, words
from scripts import audit_depth


def fixture():
    tok = ByteBPETokenizer(version=3)
    model = MedhaTransformer(ModelConfig(vocab_size=tok.vocab_size, block_size=192, n_layers=3,
                                        n_embed=16, n_heads=2, n_kv_heads=1))
    return model.eval(), tok


class DepthTests(unittest.TestCase):
    def test_pointer_cannot_read_across_packed_documents(self) -> None:
        model, vocab = fixture()
        model.word_pointer = WordPointer(vocab)
        ids = torch.tensor([[3, 1, 2, 4]])
        with self.assertRaisesRegex(ValueError, "packed documents"):
            model(ids, document_ids=torch.tensor([[0, 0, 1, 1]]))

    def test_exact_expansion_and_independent_blocks(self):
        source, _ = fixture()
        ids = torch.tensor([[3, 1, 2]])
        extended = deepen.expand(source).eval()
        self.assertEqual(len(extended.blocks), 100)
        self.assertEqual(len({b.attention.q_proj.weight.data_ptr() for b in extended.blocks}), 100)
        torch.testing.assert_close(source(ids)[0], extended(ids)[0], rtol=0, atol=0)
        self.assertTrue(all(p.requires_grad for p in extended.blocks[2:-1].parameters()))
        for block in (extended.blocks[0], extended.blocks[1], extended.blocks[-1]):
            self.assertFalse(any(p.requires_grad for p in block.parameters()))
        self.assertTrue(all(p.requires_grad for p in source.parameters()))
        with self.assertRaises(ValueError):
            deepen.expand(source, depth=3)

    def test_zero_residuals_receive_gradients(self):
        source, _ = fixture()
        model = deepen.expand(source, depth=6)
        tokens = torch.tensor([[1, 2, 3, 4]])
        loss = model(tokens, tokens)[1]
        loss.backward()
        for block in model.blocks[2:-1]:
            self.assertGreater(block.attention.out_proj.weight.grad.abs().sum().item(), 0.)
            self.assertGreater(block.feed_forward.down_proj.weight.grad.abs().sum().item(), 0.)

    def test_cached_features_match_full_network(self):
        net, _ = fixture()
        x = torch.tensor([[3, 7, 2], [1, 5, 2]])
        h = depth_tune.cache_prefix(net, x, 2, batch=1)
        self.assertFalse(h.requires_grad)
        last, _ = net.blocks[-1](h)
        torch.testing.assert_close(net.lm_head(net.norm(last)), net(x)[0])

    def test_frozen_sets_and_boundaries(self):
        frozen = [(audit_depth.original_lists(), "5a9623568b23cf4a44024e58ad106589bc40e48ef2c423759034dfeae7ed474f"),
                  (instruction_data.flatten(remember.conversations("new_names")),
                   "97757c485b5f5b0f85fe4bba7a55eabcb4f507aa2d1da03dfa87127a93c9f444")]
        for rows, sha in frozen:
            self.assertEqual(hashlib.sha256(serialize(rows)).hexdigest(), sha)
        for row in recall_data.under_over((17,)) + recall_data.under_over((17,), test=True):
            prompt, code = row[0]["content"], row[1]["content"]
            self.assertIn("if x < 17" if "under" in prompt else "if x > 17", code)
            self.assertIn("sum(1" if "count" in prompt else "sum(x", code)

    def test_held_out_spellings_and_templates(self):
        val = [dialogue("held-out question", "ok")]
        for name in recall_data.RESERVED + recall_data.FRESH:
            with self.assertRaisesRegex(ValueError, "spelling"):
                recall_data.validate([dialogue(f"I am {name}.", "ok")], val)
        with self.assertRaisesRegex(ValueError, "wording"):
            recall_data.validate(recall_data.under_over((17,), test=True), val)


class PointerTests(unittest.TestCase):
    def setUp(self):
        self.net, self.tok = fixture()
        self.head = WordPointer(self.tok).eval()
        self.net.word_pointer = self.head
        self.chat = dialogue("I am Eve.", "OK", "Call me Mia.", "OK", "What is my name?")
        self.prompt = torch.tensor([self.tok.encode_chat(self.chat, add_assistant_prompt=True)])
        self.reply = self.tok.encode("Mia") + [self.tok.eos_token_id]

    def test_literal_words_and_script_boundaries(self):
        self.assertEqual(words("改成Mia吧。"), ["改成", "Mia", "吧"])
        self.assertIn("नमस्ते", words("नमस्ते!"))
        self.assertIn("Zoë", words("I am Zoë."))
        self.assertIsNone(features(("one", "abc " * 25), "which?"))
        self.assertIsNone(features(("one", "two"), "x" * 129))

    def test_only_preceding_user_text_is_available(self):
        history = [{"role": "system", "content": "private"}] + self.chat
        ids = self.tok.encode_chat(history, add_assistant_prompt=True)
        with patch.object(self.head, "select", return_value=None) as choose:
            list(self.head.plans(ids))
            choose.assert_called_once_with(("I am Eve.", "Call me Mia.", "What is my name?"))
        with patch.object(self.head, "select", return_value=None) as choose:
            for marker in ("<tool_call>", "<tool_result>", "<system>", "<assistant>"):
                malformed = self.prompt[0].tolist()
                malformed[2] = self.tok.special_token_ids[marker]
                self.assertEqual(list(self.head.plans(malformed)), [])
            choose.assert_not_called()

    def test_literal_markers_cannot_create_a_turn(self):
        row = dialogue("one <assistant> two <user> three <assistant> four <user> five")
        ids = self.tok.encode_chat(row, add_assistant_prompt=True)
        with patch.object(self.head, "select") as choose:
            self.assertEqual(list(self.head.plans(ids)), [])
            choose.assert_not_called()

    def test_causal_copy_and_cache_equivalence(self):
        ids = torch.tensor([self.prompt[0].tolist() + self.reply[:-1]])
        with patch.object(self.head, "select", return_value=(self.reply, 10.0)):
            full = self.net(ids)[0]
            for index in range(len(self.reply)):
                end = self.prompt.size(1) + index
                causal = self.net(ids[:, :end])[0]
                torch.testing.assert_close(causal[:, -1], full[:, end-1])
            _, _, kv = self.net(self.prompt[:, :5], use_cache=True)
            for kwargs in ({"use_cache": False}, {"use_cache": True}, {"cache_dtype": torch.float16},
                           {"prefix_key_values": kv, "prefix_length": 5}):
                out = self.net.generate(self.prompt, 8, top_k=1, eos_token_id=self.tok.eos_token_id, **kwargs)
                self.assertEqual(out[0, self.prompt.shape[1]:].tolist(), self.reply)
            with self.assertRaisesRegex(ValueError, "prior_tokens"):
                self.net(self.prompt[:, 5:], past_key_values=kv, use_cache=True)

    def test_abstention_or_different_prefix_keeps_native_logits(self):
        with patch.object(self.head, "select", return_value=None):
            base = self.net(self.prompt)[0]
        with patch.object(self.head, "select", return_value=(self.reply, 8.)):
            different = torch.tensor([self.prompt[0].tolist()+[self.tok.encode("X")[0]]])
            computed = self.net(different)[0]
        self.net.word_pointer = None
        torch.testing.assert_close(base, self.net(self.prompt)[0])
        torch.testing.assert_close(computed[:, -1], self.net(different)[0][:, -1])

    def test_checkpoint_roundtrip_and_version_guard(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "test.pt"
            save_checkpoint(path, self.net, self.tok)
            restored, _ = load_checkpoint(path, "cpu")
            self.assertIsNotNone(restored.word_pointer)
            torch.testing.assert_close(restored(self.prompt)[0], self.net(self.prompt)[0])
            state = torch.load(path, map_location="cpu", weights_only=True)
            state["word_pointer_version"] = 999
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, "pointer"):
                load_checkpoint(path, "cpu")

    def test_unconfident_head_and_oversize_inputs_abstain(self):
        with torch.no_grad():
            for parameter in self.head.parameters():
                parameter.zero_()
        self.assertIsNone(self.head.select(("I am Pat", "Now Lee", "First name?")))
        self.assertIsNone(self.head.select(("x " * 120, "Now Lee", "First name?")))

    def test_invalid_role_and_untrusted_source_never_pass_to_selector(self):
        ids = self.tok.encode_chat(self.chat, add_assistant_prompt=True)
        ids[1] = self.tok.special_token_ids["<tool_result>"]
        with patch.object(self.head, "select") as choose:
            self.assertEqual(list(self.head.plans(ids)), [])
            self.assertEqual(list(self.head.plans(ids[1:])), [])
            choose.assert_not_called()

    def test_no_name_or_list_leakage_in_any_training_stage(self):
        import re
        from medha_local_llm import train_pointer
        from medha_local_llm.train import prompt_key

        reserved = re.compile(r"(?<![A-Za-z])(?:" + "|".join(recall_data.RESERVED + recall_data.FRESH)
                              + r")(?![A-Za-z])", re.I)
        examples = train_pointer.examples()
        self.assertFalse(any(reserved.search(value) for example in examples for value in example))
        rows, valid = recall_data.datasets()
        focus = depth_tune.practice()
        recall_data.validate(focus, valid)
        question = {re.sub(r"\d+", "#", r[0]["content"]) for r in audit_depth.original_lists()}
        self.assertFalse(any(re.sub(r"\d+", "#", r[0]["content"]) in question for r in rows + focus + valid))
        self.assertEqual(len({prompt_key(r) for r in focus}), len(focus))
