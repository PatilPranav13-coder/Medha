import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import torch

try:
    from medha_local_llm.model import load_checkpoint
    from medha_local_llm.prepare_1b import learn_bpe, prepare
    from medha_local_llm.pretrain_1b import load_dataset, parser, train
    from medha_local_llm.tokenizer import ByteBPETokenizer, _PRETOKEN
except ModuleNotFoundError:  # Repo-root data commands are required, even for fixture setup.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from medha_local_llm.model import load_checkpoint
    from medha_local_llm.prepare_1b import learn_bpe, prepare
    from medha_local_llm.pretrain_1b import load_dataset, parser, train
    from medha_local_llm.tokenizer import ByteBPETokenizer, _PRETOKEN


def row(record_id, split, text, status="approved", cluster=None):
    return {
        "schema_version": "1.0.0", "record_id": record_id, "dataset_split": split, "text": text,
        "provenance": {"source_dataset": "synthetic-test", "underlying_license": "test fixture",
                       "usage_status": status, "duplicate_cluster_id": cluster},
    }


class NativeTrainingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = self.root / "docs.jsonl"
        self.out = self.root / "tokens"
        self.train_row = row("a", "train", "the torque and stress equations in engineering " * 20)
        self.validation_row = row("b", "validation", "density is mass divided by volume " * 20)
        self.test_row = row("c", "test", "sealed text that must not affect the run " * 20)

    def write(self, *rows):
        self.source.write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8")

    def test_weighted_bpe_matches_existing_exact_merge_order(self):
        source = "habab habab café café हे हे हे -- --"
        expected = ByteBPETokenizer.train(source, vocab_size=286)
        self.assertEqual(learn_bpe(Counter(_PRETOKEN.findall(source)), 286).state(), expected.state())

    def test_test_split_never_affects_tokenizer_or_training_files(self):
        self.write(self.train_row, self.validation_row, self.test_row)
        report = prepare(self.source, self.out, 270, 4096)
        self.write(self.train_row, self.validation_row)
        report_without_test = prepare(self.source, self.root / "tokens2", 270, 4096)
        self.assertEqual(report, report_without_test)
        self.assertEqual(report["splits"]["train"]["documents"], 1)

    def test_rejects_unapproved_and_cross_split_duplicates(self):
        bad = row("b", "validation", "unreviewed", status="hold")
        self.write(self.train_row, bad)
        with self.assertRaisesRegex(ValueError, "not approved"):
            prepare(self.source, self.out, 270, 4096)
        self.write(self.train_row, row("b", "validation", self.train_row["text"].strip()))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            prepare(self.source, self.out, 270, 4096)
        self.assertFalse(self.out.exists())

    def test_rejects_known_near_duplicate_across_splits(self):
        self.write(row("a", "train", self.train_row["text"], cluster="together"),
                   row("b", "validation", self.validation_row["text"], cluster="together"))
        with self.assertRaisesRegex(ValueError, "near-duplicate cluster"):
            prepare(self.source, self.out, 270, 4096)

    def test_rejects_token_file_corruption(self):
        self.write(self.train_row, self.validation_row)
        prepare(self.source, self.out, 270, 4096)
        path = self.out / "train.bin"
        data = path.read_bytes()
        path.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        with self.assertRaisesRegex(ValueError, "token digest"):
            load_dataset(self.out, 8)

    def test_seeded_native_pretrain_and_resume_match_one_run(self):
        self.write(self.train_row, self.validation_row)
        prepare(self.source, self.out, 270, 4096)
        common = [
            "--data", str(self.out), "--preset", "tiny", "--device", "cpu", "--sequence", "8",
            "--micro-batch", "1", "--accumulate", "2", "--warmup", "1",
            "--schedule-steps", "4", "--save-every", "1", "--eval-batches", "1",
        ]
        saved = self.root / "resume.pt"
        full = self.root / "full.pt"
        exported = self.root / "weights.pt"
        train(parser().parse_args(common + ["--steps", "1", "--checkpoint", str(saved)]))
        train(parser().parse_args(common + [
            "--steps", "2", "--checkpoint", str(saved), "--resume", str(saved), "--export", str(exported),
        ]))
        train(parser().parse_args(common + ["--steps", "2", "--checkpoint", str(full)]))
        a, _ = load_checkpoint(exported, "cpu")
        b, _ = load_checkpoint(full, "cpu")
        for key in a.state_dict():
            torch.testing.assert_close(a.state_dict()[key], b.state_dict()[key], rtol=0, atol=0)
        self.assertNotIn("training", torch.load(exported, weights_only=True))
        self.assertEqual(torch.load(saved, weights_only=True)["training"]["step"], 2)
