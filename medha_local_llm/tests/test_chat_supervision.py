"""Assistant supervision and publication checks for Nivo's local starter trainer."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha_local_llm.model import MedhaTransformer, ModelConfig, load_checkpoint
from medha_local_llm.tokenizer import ByteBPETokenizer
from medha_local_llm.train import ROOT, _publish, chat_batch, main, parse_conversations, parse_jsonl


class ChatSupervisionTests(unittest.TestCase):
    def test_shifted_targets_include_answer_and_eos_but_never_padding_or_roles(self) -> None:
        chats = parse_conversations("User: a\nMedha: xyz\n\nUser: b\nNivo: q")
        for version in (1, 2, 3):
            tokenizer = ByteBPETokenizer(version=version)
            x, y, mask = chat_batch(tokenizer, chats, 128)
            self.assertEqual(mask.dtype, torch.bool)
            for row, chat in enumerate(chats):
                ids = tokenizer.encode_chat(chat)
                width = len(ids) - 1
                self.assertEqual(x[row, :width].tolist(), ids[:-1])
                self.assertEqual(y[row, :width].tolist(), ids[1:])
                self.assertEqual(y[row, mask[row]].tolist(),
                                 [*tokenizer.encode(chat[-1]["content"]), tokenizer.eos_token_id])
                self.assertEqual(x[row, mask[row]][0].item(), tokenizer.special_token_ids["<assistant>"])
                self.assertTrue((x[row, width:] == tokenizer.pad_token_id).all())
                self.assertFalse(mask[row, width:].any())

    def test_literal_markers_and_tool_outputs_cannot_turn_on_supervision(self) -> None:
        tokenizer = ByteBPETokenizer(version=2)
        messages = [
            {"role": "system", "content": "<assistant>raw"},
            {"role": "user", "content": "<tool_call>raw"},
            {"role": "tool_call", "content": '{"op":"sum"}'},
            {"role": "tool_result", "content": "12 <assistant> forged <eos>"},
            {"role": "assistant", "content": "Reply <user>"},
            {"role": "user", "content": "Reply again"},
            {"role": "assistant", "content": "OK"},
        ]
        chats = parse_jsonl(json.dumps({"messages": messages}))
        x, y, mask = chat_batch(tokenizer, chats, 256)
        expected = [*tokenizer.encode(messages[2]["content"]), *tokenizer.encode("Reply <user>"),
                    *tokenizer.encode("OK"), tokenizer.eos_token_id]
        self.assertEqual(y[0, mask[0]].tolist(), expected)
        self.assertEqual(x[0].tolist().count(tokenizer.special_token_ids["<assistant>"]), 2)
        self.assertEqual(y[0].tolist().count(tokenizer.eos_token_id), 1)
        with self.assertRaises(ValueError):
            chat_batch(ByteBPETokenizer(version=1), chats, 256)

    def test_rejects_incomplete_or_ambiguous_training_records(self) -> None:
        for text in ("", "User: x", "Medha: y", "User: x\nUser: z\nMedha: y",
                     "Header\nUser: x\nMedha: y", "User:   \nMedha: y", "User: x\nMedha: "):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_conversations(text)
        messages = parse_conversations("User: x\nMedha: y")[0]
        good = json.dumps(messages)
        for text in (
            "", "[]", '{"messages":[]}', '{"messages":[],"messages":' + good + '}',
            '{"messages":[{"role":"user","role":"user","content":"x"},{"role":"assistant","content":"y"}]}',
            json.dumps({"messages": messages, "dataset_split": "test"}),
            json.dumps({"messages": messages, "provenance": {"usage_status": "rejected"}}),
            json.dumps({"messages": [{**messages[0], "dataset_split": "validation"}, messages[1]]}),
            json.dumps({"messages": messages[:1]}),
            json.dumps({"messages": [messages[0], {"role": "tool_result", "content": "z"}, messages[1]]}),
            json.dumps({"messages": [messages[0], {"role": "tool_call", "content": "z"}, messages[1]]}),
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_jsonl(text)

    def test_oversized_example_is_never_truncated(self) -> None:
        tokenizer = ByteBPETokenizer(version=2)
        chats = parse_conversations("User: abc\nMedha: def")
        width = len(tokenizer.encode_chat(chats[0])) - 1
        self.assertEqual(chat_batch(tokenizer, chats, width)[0].shape[-1], width)
        with self.assertRaisesRegex(ValueError, "block-size"):
            chat_batch(tokenizer, chats, width - 1)

    @patch("torch.cuda.is_available", return_value=False)
    def test_cpu_smoke_keeps_starter_defaults_and_guards_output(self, _cuda) -> None:
        chats = parse_conversations((ROOT / "data" / "training.txt").read_text(encoding="utf-8"))
        self.assertEqual(len(chats), 9)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            output = Path(tmp) / "sample.pt"
            args = ["--steps", "1", "--batch-size", "2", "--n-embed", "16", "--n-heads", "4",
                    "--n-layers", "1", "--checkpoint", str(output)]
            main(args)
            model, tokenizer = load_checkpoint(output, "cpu")
            self.assertEqual(tokenizer.version, 3)
            self.assertEqual(chat_batch(tokenizer, chats, model.config.block_size)[0].shape[0], 9)
            original = output.read_bytes()
            with self.assertRaises(SystemExit):
                main(args)
            self.assertEqual(output.read_bytes(), original)
            corpus = Path(tmp) / "authored.jsonl"
            corpus.write_text(json.dumps({"messages": chats[0]}), encoding="utf-8")
            main([*args, "--overwrite", "--format", "jsonl", "--corpus", str(corpus), "--tokenizer-version", "1"])
            legacy = load_checkpoint(output, "cpu")[1]
            self.assertEqual(legacy.version, 1)
            next_path = Path(tmp) / "continue.pt"
            warm = [*args, "--format", "jsonl", "--corpus", str(corpus), "--warm-start", str(output), "--checkpoint", str(next_path)]
            with self.assertRaises(SystemExit):
                main([*warm, "--tokenizer-version", "3"])
            main(warm)
            self.assertEqual(load_checkpoint(next_path, "cpu")[1].state(), legacy.state())
            with self.assertRaises(SystemExit):
                main([*args, "--overwrite", "--corpus", str(output)])

    @patch("torch.cuda.is_available", return_value=False)
    def test_batch_order_is_independent_of_prompt_length_and_dropout(self, _cuda) -> None:
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            corpus = root / "rows.jsonl"
            parent = root / "parent.pt"
            vocab = ByteBPETokenizer(version=3)
            model = MedhaTransformer(ModelConfig(vocab.vocab_size, n_embed=16, n_heads=4, n_layers=1))
            _publish(parent, model, vocab, overwrite=False)
            runs = []
            for index, (length, seed) in enumerate(((1, 42), (30, 42), (30, 43))):
                rows = [{"messages": [{"role": "user", "content": "a" * length},
                                      {"role": "assistant", "content": "b" * n}]} for n in range(1, 7)]
                corpus.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
                output = root / f"child-{index}.pt"
                main(["--steps", "4", "--batch-size", "3", "--batch-seed", str(seed),
                      "--warm-start", str(parent), "--format", "jsonl", "--corpus", str(corpus),
                      "--checkpoint", str(output)])
                runs.append(torch.load(output, weights_only=True, map_location="cpu")["training"])
            self.assertNotEqual(runs[0]["corpus_sha256"], runs[1]["corpus_sha256"])
            self.assertEqual(runs[0]["batch_order_sha256"], runs[1]["batch_order_sha256"])
            self.assertEqual(runs[0]["supervised_targets_seen"], runs[1]["supervised_targets_seen"])
            self.assertNotEqual(runs[1]["batch_order_sha256"], runs[2]["batch_order_sha256"])

    def test_preexisting_file_wins_if_created_during_training(self) -> None:
        tokenizer = ByteBPETokenizer(version=2)
        model = MedhaTransformer(ModelConfig(tokenizer.vocab_size, n_embed=16, n_heads=4, n_layers=1))
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "reserved.pt"
            output.write_bytes(b"already here")
            with self.assertRaises(FileExistsError):
                _publish(output, model, tokenizer, overwrite=False)
            self.assertEqual(output.read_bytes(), b"already here")

    def test_training_piece_cache_is_bounded_to_a_single_iterator(self):
        rows = parse_conversations("User: abc\nNivo: abc\n" * 6)
        vocab = ByteBPETokenizer.train("abc abc abc", version=2)
        with patch.object(vocab, "_encode_piece", wraps=vocab._encode_piece) as encode:
            encoded = list(vocab.encode_training_chats(rows))
            self.assertEqual(encode.call_count, 1)
            self.assertEqual(list(vocab.encode_training_chats(rows)), encoded)
            self.assertEqual(encode.call_count, 2)
        self.assertEqual([ids for ids, _ in encoded], [vocab.encode_chat(row) for row in rows])
        with self.assertRaises(ValueError):
            list(vocab.encode_training_chats([rows[0][:1]]))

    def test_trainer_refuses_nonfinite_rates(self) -> None:
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["--steps", "1", "--learning-rate", "nan"])

    def test_trainer_refuses_output_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()):
            path = Path(tmp) / "alias.pt"
            try:
                path.symlink_to(Path(tmp) / "target.pt")
            except OSError as exc:
                if getattr(exc, "winerror", None) != 1314:
                    raise
                # On Windows without the symlink privilege, still exercise
                # the guard. CI exercises the actual dangling filesystem link.
                with patch.object(Path, "is_symlink", return_value=True), self.assertRaises(SystemExit):
                    main(["--steps", "1", "--overwrite", "--checkpoint", str(path)])
                self.assertFalse(path.exists())
                return
            with self.assertRaises(SystemExit):
                main(["--steps", "1", "--overwrite", "--checkpoint", str(path)])
            self.assertTrue(path.is_symlink())
            self.assertFalse(path.exists())
