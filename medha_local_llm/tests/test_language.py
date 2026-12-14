"""Small offline equivalence checks. No network or third-party model files."""
import copy
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from medha_local_llm import language_adapter as transfer
from medha_local_llm import qwen
from medha_local_llm.language_data import Example, examples
from medha_local_llm.model import MedhaTransformer, ModelConfig
from medha_local_llm.tokenizer import ByteBPETokenizer
from medha_local_llm.train_language import features, fit, loss


class LanguageTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(47)
        self.codec = ByteBPETokenizer()
        self.net = MedhaTransformer(ModelConfig(vocab_size=self.codec.vocab_size, n_embed=16,
            ffn_width=37, qkv_bias=True, n_layers=2, n_heads=4, n_kv_heads=2, dropout=0.,
            block_size=512)).eval().requires_grad_(False)

    def test_custom_projection_and_prefill_match_full_logits(self):
        x = torch.tensor([[42, 19, 88]])
        full, _ = self.net(x)
        slim, _, slim_kv = self.net(x, use_cache=True, last_logit_only=True)
        self.assertEqual(self.net.blocks[0].feed_forward.up_proj.out_features, 37)
        self.assertIsNotNone(self.net.blocks[0].attention.q_proj.bias)
        self.assertEqual(slim.shape[1], 1)
        torch.testing.assert_close(full[:, -1:], slim)
        self.assertEqual(slim_kv[0][0].shape[-2], x.shape[1])
        with self.assertRaises(ValueError):
            self.net(x, x, last_logit_only=True)
        for kwargs in ({"ffn_width": 0}, {"qkv_bias": 1}):
            with self.assertRaises(ValueError):
                ModelConfig(vocab_size=256, **kwargs)

    def test_frozen_features_equal_merged_forward_and_match_gradients(self):
        item = Example("code", ("Short", "Ok", "Continue"), "abcdef", "local")
        data = features(self.net, self.codec, [item])
        adapter = transfer.make_adapter(self.net)
        torch.nn.init.normal_(adapter.b.weight, std=.02)
        targets = self.codec.encode(item.answer) + [self.codec.eos_token_id]
        prefix = self.codec.encode_chat(item.messages(), add_assistant_prompt=True)
        tokens = torch.tensor([prefix + targets[:-1]])
        self.assertEqual(data.targets.tolist(), targets)
        indexed = torch.arange(len(targets))
        predicted = loss(self.net, adapter, data, indexed)
        predicted.backward()
        twin = copy.deepcopy(adapter)
        twin.zero_grad()
        layer = self.net.blocks[-1].feed_forward.down_proj
        with layer.register_forward_hook(lambda m, args, out: out + twin(args[0])):
            logits, _ = self.net(tokens)
            full = torch.nn.functional.cross_entropy(logits[0, -len(targets):], data.targets)
            full.backward()
        torch.testing.assert_close(predicted, full)
        for a, b in zip(adapter.parameters(), twin.parameters(), strict=True):
            torch.testing.assert_close(a.grad, b.grad)
        transfer.merge(self.net, adapter)
        merged, _ = self.net(tokens)
        torch.testing.assert_close(merged, logits)

    def test_optimizer_updates_only_the_adapter(self):
        data = features(self.net, self.codec, [Example("chat", ("Hello",), "Yes", "sample")])
        adapter = transfer.make_adapter(self.net)
        before = copy.deepcopy(self.net.state_dict())
        curve = fit(self.net, adapter, data, data, steps=12, lr=.01)
        self.assertLess(min(x["dev_nll"] for x in curve), curve[0]["dev_nll"])
        for k, w in self.net.state_dict().items():
            self.assertTrue(torch.equal(w, before[k]))
        with self.assertRaises(ValueError):
            fit(self.net.train(), adapter, data, data, steps=1, lr=.01)

    def test_splits_share_neither_identities_nor_requests(self):
        sets = [examples(split) for split in ("train", "dev", "test")]
        self.assertEqual(list(map(len, sets)), [160, 32, 64])
        for key in (lambda t: t.key, lambda t: t.history):
            parts = [{key(t) for t in split} for split in sets]
            self.assertEqual(len(set.union(*parts)), sum(map(len, parts)))

    def test_utf8_split_and_byte_mapping(self):
        self.assertEqual(len(set(qwen._byte_alphabet())), 256)
        self.assertEqual(qwen._byte_alphabet()[32], "Ġ")
        self.assertEqual(list(qwen.pieces("I'm 12.\n三米 café")), ["I", "'m", " ", "1", "2", ".\n", "三米", " café"])

    def test_base_bytes_must_match_size_and_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokenizer.json"
            with patch.dict(qwen.FILES, {path.name: (3, hashlib.sha256(b"abc").hexdigest())}):
                for bad in (b"ab", b"abcd", b"abd"):
                    path.write_bytes(bad)
                    with self.assertRaises(ValueError):
                        qwen.verified(path)
                path.write_bytes(b"abc")
                self.assertEqual(qwen.verified(path), b"abc")

    def test_adapter_fails_closed_before_deserialization_and_on_wrong_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "adapter.pt"
            adapter = transfer.make_adapter(self.net)
            digest = transfer.save_adapter(path, adapter)
            with self.assertRaises(FileExistsError):
                transfer.save_adapter(path, adapter)
            loaded = transfer.read_adapter(path, self.net, digest)
            torch.testing.assert_close(loaded.state_dict(), adapter.state_dict())
            with patch.object(torch, "load") as deserialize:
                with self.assertRaises(ValueError):
                    transfer.read_adapter(path, self.net, "0"*64)
                path.write_bytes(bytes(transfer.MAX_BYTES+1))
                with self.assertRaises(ValueError):
                    transfer.read_adapter(path, self.net, hashlib.sha256(path.read_bytes()).hexdigest())
                deserialize.assert_not_called()
            for revision in ("other", qwen.REVISION):
                if revision == qwen.REVISION:
                    with torch.no_grad():
                        adapter.a.weight.fill_(float("nan"))
                torch.save({"format": transfer.VERSION, "base": qwen.BASE, "revision": revision,
                            "state": adapter.state_dict()}, path)
                with self.assertRaises(ValueError):
                    transfer.read_adapter(path, self.net, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_explicit_setup_verifies_before_publishing_and_preserves_existing_files(self):
        import io
        from medha_local_llm import fetch_language_base as setup

        files = {"tokenizer.json": (3, hashlib.sha256(b"abc").hexdigest())}
        with tempfile.TemporaryDirectory() as tmp, patch.object(setup, "FILES", files), \
                patch.object(setup.urllib.request, "urlopen") as download:
            root = Path(tmp)
            path = root / "tokenizer.json"
            for invalid in (b"a", b"abcde", b"xyz"):
                download.return_value = io.BytesIO(invalid)
                with self.assertRaises(ValueError):
                    setup.fetch(root)
                self.assertFalse(path.exists())
            download.return_value = io.BytesIO(b"abc")
            setup.fetch(root)
            self.assertEqual(path.read_bytes(), b"abc")
            download.reset_mock()
            setup.fetch(root)
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                setup.fetch(root)
            download.assert_not_called()
            self.assertEqual(path.read_bytes(), b"bad")

    def test_bank_requires_matched_pairs_without_omissions_or_provider_errors(self):
        from evals.capability.language import aggregate, partition

        parts = []
        for i in range(4):
            rows = [{"id": t["id"], "category": t["category"], "passed": True, "error_type": None}
                    for t in partition(i, 4)]
            parts.append({"index": i, "count": 4, "adapter_sha256": "a"*64,
                          "base_truncated": 0, "adapter_truncated": 0, "fingerprint": "b"*64,
                          "before": copy.deepcopy(rows), "after": rows})
        parts[0]["before"][0]["passed"] = False
        parts[1]["after"][0]["passed"] = False
        report = aggregate(parts)
        self.assertEqual((report["total"], report["before"], report["after"]), (210, 209, 209))
        self.assertEqual((report["gained"], report["lost"]), (1, 1))
        self.assertFalse(report["production_promotion_eligible"])
        for invalid in ([], parts[:-1], parts + [parts[1]], [dict(parts[0], adapter_sha256="c"*64), *parts[1:]]):
            with self.assertRaises(ValueError):
                aggregate(invalid)
        for change in ({"id": "unexpected"}, {"error_type": "RuntimeError"}, {"passed": 1},
                       {"checker_note": "Python worker unavailable"}):
            invalid = copy.deepcopy(parts)
            invalid[0]["after"][0].update(change)
            with self.assertRaises(ValueError):
                aggregate(invalid)
        parts[0]["before"].pop()
        with self.assertRaises(ValueError):
            aggregate(parts)

    def test_overlapping_byte_pair_merges_invalidate_both_neighbors(self):
        codec = object.__new__(qwen.QwenCodec)
        codec._bytes = list(range(256))
        a, b, c = map(ord, "abc")
        codec._merges = {(b, c): (0, 256), (a, b): (1, 257), (c, a): (2, 258),
                         (a, 256): (3, 259), (259, 259): (4, 260), (a, a): (5, 261)}
        self.assertEqual(codec.encode("abcabcabc"), [260, 259])
        self.assertEqual(codec.encode("aaaaa"), [261, 261, a])
        self.assertEqual(codec.encode("abc"*5000), [260]*2500)

    def test_variable_length_batches_score_only_reply_positions(self):
        short = Example("format", ("Test",), "A", "short")
        long = Example("conversation", ("A", "B", "Say hello to everyone."), "Hello!", "long")
        combined = features(self.net, self.codec, [long, short])
        solo = [features(self.net, self.codec, [item]) for item in (short, long)]
        for name in ("inputs", "residual", "targets"):
            torch.testing.assert_close(getattr(combined, name), torch.cat([getattr(item, name) for item in solo]))

    def test_expanded_curriculum_has_fresh_holdouts_and_balanced_readings(self):
        train, dev, test = [examples(s, 2) for s in ("train", "dev", "test")]
        self.assertEqual([len(train), len(dev), len(test)], [280, 56, 64])
        old_test = examples("test", 1)
        parts = [train, dev, test, old_test]
        for attribute in ("history", "key"):
            unique = [{getattr(row, attribute) for row in rows} for rows in parts]
            self.assertEqual(len(set.union(*unique)), sum(map(len, unique)))
        for split in (train, dev, test):
            for item in split:
                if item.skill != "evidence":
                    continue
                left, right, query = item.history[0].splitlines()
                linked = [line for line in (left, right) if line.split()[1] in query]
                if item.answer == "unknown":
                    self.assertEqual(linked, [])
                else:
                    self.assertEqual(len(linked), 1)
                    label, _, _, value, unit = linked[0].split()
                    self.assertEqual(item.answer, f"{value} {unit[:-1]} {label}")
        with self.assertRaises(ValueError):
            examples("train", 42)
