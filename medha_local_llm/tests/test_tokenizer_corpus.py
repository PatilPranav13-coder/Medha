"""Only local, authored text. No network or long model training."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from medha_local_llm import eval_tokenizer, tokenizer_corpus, train
from medha_local_llm.model import load_checkpoint
from medha_local_llm.tokenizer import ByteBPETokenizer


class CorpusTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "mix.json"
        self.files = {
            "a": "ab ab ab ab ab ab ab ab", "b": "निवो निवो", "c": "if x:\r\n    return x\r\n",
            "d": "नया पाठ", "e": "print(π)\r\n", "f": "ν = 1\n",
        }
        for name, text in self.files.items():
            (self.root / name).write_bytes(text.encode())
        self.manifest = {
            "hi": {"train": ["b"], "weight": 3, "heldout": ["d"]},
            "code": {"train": ["a", "c"], "heldout": ["e", "f"]},
        }
        self.write()

    def write(self):
        self.path.write_text(json.dumps(self.manifest), encoding="utf-8")

    def test_weight_is_exact_multiplicity_and_holdout_never_affects_ids(self):
        corpus = tokenizer_corpus.load_corpus(self.path)
        self.assertEqual(corpus.training[-1].text, self.files["c"])
        expected = ByteBPETokenizer.train([self.files[k] for k in "bbbac"], 300)
        self.assertEqual(corpus.fit(300).state(), expected.state())
        self.assertNotEqual(corpus.fit(272).merges, ByteBPETokenizer.train(
            [self.files[k] for k in "bac"], 272).merges)
        (self.root / "f").write_text("unseen" * 800, encoding="utf-8")
        alternate = tokenizer_corpus.load_corpus(self.path)
        self.assertEqual(corpus.training_sha256, alternate.training_sha256)
        self.assertNotEqual(corpus.heldout_sha256, alternate.heldout_sha256)
        self.assertEqual(corpus.fit(300).state(), alternate.fit(300).state())

    def test_size_checked_before_tokenizing_files(self):
        corpus = tokenizer_corpus.load_corpus(self.path)
        with patch.object(tokenizer_corpus, "pretokenize", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "vocab_size.*271"):
                corpus.fit(270)
            self.assertEqual(corpus.fit(271).vocab_size, 271)

    def test_balance_overrides_and_evaluation_only_groups(self):
        self.manifest = {"ja-JP": {"train": ["a"]}, "zh_CN": {"train": ["b"]},
                         "python": {"train": ["c"]}, "zh-Hant": {"train": ["e"], "weight": 1},
                         "chat": {"heldout": ["d", "f"]}}
        self.write()
        plain = tokenizer_corpus.load_corpus(self.path)
        balanced = tokenizer_corpus.load_corpus(self.path, balance="ja-zh-code")
        self.assertEqual([d.weight for d in plain.training], [1] * 4)
        self.assertEqual([d.weight for d in balanced.training], [3, 3, 2, 1])
        self.assertEqual(plain.heldout_sha256, balanced.heldout_sha256)
        self.assertNotEqual(plain.training_sha256, balanced.training_sha256)
        expected = ByteBPETokenizer.train([self.files[c] for c in "aaabbbcce"], 342)
        self.assertEqual(balanced.fit(342).state(), expected.state())
        with self.assertRaisesRegex(ValueError, "balance"):
            tokenizer_corpus.load_corpus(self.path, balance="unknown")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            train.main(["--tokenizer-balance", "ja-zh-code"])
        self.manifest = {"chat": {"heldout": ["d"]}}
        self.write()
        with self.assertRaisesRegex(ValueError, "training file"):
            tokenizer_corpus.load_corpus(self.path)
        self.manifest["chat"]["weight"] = 2
        self.write()
        with self.assertRaisesRegex(ValueError, "Evaluation-only"):
            tokenizer_corpus.load_corpus(self.path)

    def test_canonical_file_duplicates_and_bad_weights_are_errors(self):
        for weight in (0, -2, "2", True, 1.5):
            self.manifest["hi"]["weight"] = weight
            self.write()
            with self.assertRaisesRegex(ValueError, "weight"):
                tokenizer_corpus.load_corpus(self.path)
        self.manifest["hi"]["weight"] = 3
        self.write()
        (self.root / "a").write_bytes("café\r\nx".encode())
        (self.root / "d").write_bytes("cafe\u0301\nx".encode())
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            tokenizer_corpus.load_corpus(self.path)
        self.path.write_text('{"a": {}, "a": {}}')
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            tokenizer_corpus.load_corpus(self.path)

    def test_evaluation_reports_per_language_and_actual_size(self):
        self.assertEqual(eval_tokenizer.SIZES, (4096, 8192, 16384, 32768))
        with redirect_stdout(io.StringIO()) as output:
            eval_tokenizer.main([str(self.path), "--repeats", "1"])
        runs = json.loads(output.getvalue())["runs"]
        self.assertEqual([r["requested_size"] for r in runs], list(eval_tokenizer.SIZES))
        for run in runs:
            self.assertLess(run["actual_size"], run["requested_size"])
            self.assertEqual(run["total"]["files"], 3)
            self.assertGreaterEqual(run["train_seconds"], 0)
            if sys.platform in ("linux", "darwin"):
                self.assertGreater(run["process_peak_bytes_after_fit"], 0)
            for group, names in (("hi", "d"), ("code", "ef")):
                row = run["languages"][group]
                self.assertEqual(row["characters"], sum(len(self.files[k]) for k in names))
                self.assertEqual(row["round_trip_accuracy"], 1.0)
                self.assertAlmostEqual(row["tokens_per_1000_chars"], row["tokens"] * 1000 / row["characters"])
                self.assertGreaterEqual(row["encode_seconds"], 0)
        with patch.object(ByteBPETokenizer, "decode", return_value="mismatch"):
            with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()):
                eval_tokenizer.main([str(self.path), "--sizes", "280"])

    def test_training_only_manifest_can_export_but_cannot_be_scored(self):
        del self.manifest["hi"]["heldout"]
        self.write()
        target = self.root / "bpe.json"
        args = [str(self.path), "--output", str(target), "--vocab-size", "290"]
        with redirect_stdout(io.StringIO()):
            tokenizer_corpus.main(args)
            with self.assertRaises(FileExistsError):
                tokenizer_corpus.main(args)
        vocab = ByteBPETokenizer.from_state(json.loads(target.read_text()))
        self.assertEqual(vocab.state(), tokenizer_corpus.load_corpus(self.path).fit(290).state())
        with self.assertRaisesRegex(ValueError, "heldout"):
            eval_tokenizer.main([str(self.path)])

    @patch("torch.cuda.is_available", return_value=False)
    def test_one_cpu_step_uses_file_vocabulary_and_guards_inputs(self, _cuda):
        output = self.root / "tiny.pt"
        example = self.root / "chat"
        example.write_text("User: ab\nNivo: yes\n", encoding="utf-8")
        args = ["--steps", "1", "--batch-size", "1", "--n-embed", "16", "--n-heads", "4",
                "--n-layers", "1", "--vocab-size", "290", "--tokenizer-corpus", str(self.path),
                "--corpus", str(example), "--checkpoint", str(output)]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            train.main(args)
            self.assertEqual(load_checkpoint(output, "cpu")[1].state(),
                             tokenizer_corpus.load_corpus(self.path).fit(290).state())
            with self.assertRaises(SystemExit):
                train.main(args + ["--warm-start", str(output), "--checkpoint", str(self.root / "other")])
            with self.assertRaises(SystemExit):
                train.main(args + ["--overwrite", "--checkpoint", str(self.root / "d")])

    def test_multilingual_profile_is_explicit_versioned_and_overridable(self):
        self.manifest = {
            "ml-IN": {"train": ["a"]}, "ta": {"train": ["b"]}, "ar_EG": {"train": ["c"]},
            "ja": {"train": ["d"]}, "zh-Hans": {"train": ["e"]}, "python": {"train": ["f"], "weight": 1},
        }
        self.write()
        corpus = tokenizer_corpus.load_corpus(self.path, balance="multilingual-v2")
        self.assertEqual([d.weight for d in corpus.training], [3, 3, 3, 4, 5, 1])
        with self.assertRaisesRegex(ValueError, "version 2"):
            corpus.fit(300, version=1)
        target = self.root / "vocab.json"
        with redirect_stdout(io.StringIO()):
            tokenizer_corpus.main([str(self.path), "--tokenizer-balance", "multilingual-v2", "--tokenizer-version", "2",
                                   "--output", str(target), "--vocab-size", "300"])
        state = json.loads(target.read_bytes())
        self.assertEqual(state, corpus.fit(300, version=2).state())
        self.assertEqual(state["splitter"], "unicode-shortest")
        self.assertEqual(corpus.fit(271, version=2).state()["splitter"], "unicode-shortest")
        self.assertEqual(corpus.fit(300).version, 3)
        ranked = tokenizer_corpus.load_corpus(self.path)
        self.assertNotIn("splitter", ranked.fit(300, version=2).state())
        ranked.unicode_v2 = True
        self.assertEqual(ranked.fit(300, version=2).state()["splitter"], "unicode")
