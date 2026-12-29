"""Numeric alignment is supervised, causal, and absent from inference."""
import hashlib
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from medha_local_llm.model import MedhaTransformer, ModelConfig, load_checkpoint
from medha_local_llm.numeric_copy import aligned_loss, decimal_ids, links
from medha_local_llm.tokenizer import ByteBPETokenizer
from medha_local_llm.train import chat_batch, main


class CopyTests(unittest.TestCase):
    @patch("torch.cuda.is_available", return_value=False)
    def test_parent_cannot_change_while_warming_up(self, _cuda) -> None:
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            source = Path(tmp) / "parent.pt"
            child = Path(tmp) / "child.pt"
            args = ["--steps", "1", "--batch-size", "1", "--n-layers", "1", "--n-heads", "4", "--n-embed", "16"]
            main([*args, "--checkpoint", str(source)])

            def change_after_loading(*args, **kwargs):
                weights = load_checkpoint(*args, **kwargs)
                with source.open("ab") as stream:
                    stream.write(b"changed")
                return weights

            with patch("medha_local_llm.train.load_checkpoint", side_effect=change_after_loading):
                with self.assertRaisesRegex(ValueError, "checkpoint changed"):
                    main([*args, "--warm-start", str(source), "--checkpoint", str(child)])
            self.assertFalse(child.exists())

    def test_only_preceding_user_numbers_contribute(self):
        vocab = ByteBPETokenizer(version=2)
        rows = [[{"role": role, "content": text} for role, text in (
            ("system", "7"), ("user", "7 7 x <assistant>"), ("tool_call", "7"),
            ("tool_result", "7"), ("assistant", "7 x 4"), ("user", "4"), ("assistant", "4"),
        )]]
        x, y, mask = chat_batch(vocab, rows, 128)
        decimals = decimal_ids(vocab, torch.device("cpu"))
        self.assertFalse(decimals[ord("x")])
        pairs = links(x, y.masked_fill(~mask, -100), decimals, vocab)
        self.assertEqual(int(pairs.sum()), 3)
        self.assertEqual(int(pairs.triu(1).sum()), 0)
        self.assertEqual(y[pairs.any(-1)].tolist(), [ord("7"), ord("4")])
        self.assertEqual(x[pairs.any(1)].tolist(), [ord("7"), ord("7"), ord("4")])
        self.assertFalse(links(x, torch.full_like(y, -100), decimals, vocab).any())

    def test_copy_uses_exact_runs_and_offsets_with_digit_bytes(self) -> None:
        vocab = ByteBPETokenizer(version=3, digit_bytes=True)
        rows = [
            [{"role": "user", "content": "12 21 12 33 43"},
             {"role": "assistant", "content": "21 33 12 3 31"}],
            [{"role": "user", "content": "012 123"}, {"role": "assistant", "content": "12"}],
        ]
        x, y, mask = chat_batch(vocab, rows, 64)
        pairs = links(x, y.masked_fill(~mask, -100), decimal_ids(vocab, x.device), vocab)
        # Inputs begin with BOS and the user marker. The assistant marker
        # predicts the first target. Both copies of 12 are legitimate sources.
        offset = int((x[0] == vocab.special_token_ids["<assistant>"]).nonzero().item())
        actual = {(i - offset, j - 2) for i, j in pairs[0].nonzero().tolist()}
        self.assertEqual(actual, {(0, 3), (1, 4), (3, 9), (4, 10),
                                  (6, 0), (7, 1), (6, 6), (7, 7)})
        self.assertFalse(pairs[1].any())

    def test_copy_excludes_old_turns_and_unrelated_tool_values(self) -> None:
        vocab = ByteBPETokenizer(version=3)
        row = [{"role": role, "content": content} for role, content in (
            ("user", "54 56"), ("assistant", "54"), ("user", "56"),
            ("tool_call", "54"), ("tool_result", "54 56"), ("assistant", "54 56"),
        )]
        x, y, mask = chat_batch(vocab, [row], 64)
        pairs = links(x, y.masked_fill(~mask, -100), decimal_ids(vocab, x.device), vocab)
        self.assertEqual(int(pairs.sum()), 4)
        last = int((x[0] == vocab.special_token_ids["<user>"]).nonzero()[-1].item())
        self.assertFalse(pairs[0, last:, :last].any())
        self.assertEqual(pairs[0, last:].any(0).nonzero().flatten().tolist(), [last + 1, last + 2])

    def test_copy_loss_keeps_gradients_and_removes_hook(self):
        vocab = ByteBPETokenizer.train("123 ५ 123 ५ " * 6, version=2)
        decimals = decimal_ids(vocab, torch.device("cpu"))
        self.assertTrue(decimals[vocab.encode("५")[0]])
        net = MedhaTransformer(ModelConfig(vocab.vocab_size, n_embed=16, n_heads=4, n_layers=1, dropout=0))
        row = [{"role": "user", "content": "123 ५"}, {"role": "assistant", "content": "५"}]
        x, y, mask = chat_batch(vocab, [row], 64)
        y.masked_fill_(~mask, -100)
        _, base = net(x, y)
        with patch.object(net.rotary_cache, "get", wraps=net.rotary_cache.get) as get:
            loss = aligned_loss(net, x, y, vocab, decimals, 0.25)
        self.assertEqual(get.call_count, len(net.blocks) + 1)
        self.assertEqual(get.call_args.args[1], 0)
        self.assertGreater(float(loss.detach()), float(base.detach()))
        loss.backward()
        self.assertTrue(torch.isfinite(net.blocks[0].attention.q_proj.weight.grad).all())
        self.assertFalse(net.blocks[0].attention_norm._forward_hooks)
        with self.assertRaises(ValueError):
            aligned_loss(net, x.repeat(1, 513), y, vocab, decimals, 0.25)

    @patch("torch.cuda.is_available", return_value=False)
    def test_warm_start_reuses_token_ids_and_protects_the_parent(self, _cuda):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            source, child, corpus = (Path(tmp) / name for name in ("a.pt", "b.pt", "train.txt"))
            corpus.write_text("User: 123 123\nNivo: 123\n", encoding="utf-8")
            args = ["--steps", "1", "--batch-size", "1", "--corpus", str(corpus)]
            main([*args, "--n-layers", "1", "--n-heads", "4", "--n-embed", "16", "--checkpoint", str(source)])
            data = source.read_bytes()
            warm = [*args, "--warm-start", str(source), "--checkpoint", str(child)]
            for extra in (["--overwrite", "--checkpoint", str(source)], ["--tokenizer-version", "1"],
                          ["--numeric-copy-weight", "-1"], ["--numeric-copy-weight", "inf"]):
                with self.assertRaises(SystemExit):
                    main(warm + extra)
            corpus.write_text("User: ५\nNivo: new ५\n", encoding="utf-8")
            main(warm + ["--numeric-copy-weight", "0.25"])
            self.assertEqual(source.read_bytes(), data)
            metadata = torch.load(child, map_location="cpu", weights_only=True)["training"]
            self.assertEqual(metadata["warm_start_sha256"], hashlib.sha256(data).hexdigest())
            before, original = load_checkpoint(source, "cpu")
            after, loaded = load_checkpoint(child, "cpu")
            self.assertEqual(original.state(), loaded.state())
            self.assertFalse(torch.equal(before.token_embedding.weight, after.token_embedding.weight))
