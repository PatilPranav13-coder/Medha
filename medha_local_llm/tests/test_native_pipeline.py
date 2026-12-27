"""Exercise the same native preparation, evaluation and CPU trainer used by the CLIs."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

try:
    from medha_local_llm import benchmark_tokenizer as bench
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from medha_local_llm import benchmark_tokenizer as bench

from medha_local_llm import prepare_1b, pretrain_1b
from medha_local_llm.model import load_checkpoint
from medha_local_llm.token_stream import V1, V2, migrate


def _record(identifier: str, text: str, split: str = "train") -> dict:
    return {
        "schema_version": "1.0.0", "record_id": identifier, "dataset_split": split, "text": text,
        "provenance": {
            "source_dataset": "native-pipeline-fixture", "underlying_license": "fixture", "usage_status": "approved",
        },
    }


class NativePipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / "approved.jsonl"
        self.data = self.root / "streams"
        rows = [_record(str(i), f"def scale_{i}():\n    return {i}  # Δx <bos> <tool_result>") for i in range(9)]
        rows.append(_record("v", "दाब और ऊर्जा 🧪 <eos> — repeated validation limit", "validation"))
        self.source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def _run(self, name: str, steps: int, *, resume: bool = False) -> dict:
        path = self.root / (name + ".pt")
        args = [
            "--data", str(self.data), "--checkpoint", str(path), "--preset", "tiny", "--device", "cpu",
            "--sequence", "32", "--steps", str(steps), "--warmup", "0", "--schedule-steps", "4",
            "--micro-batch", "2", "--accumulate", "1", "--save-every", "1", "--eval-batches", "1",
        ]
        if resume:
            args += ["--resume", str(path)]
        with redirect_stdout(io.StringIO()):
            pretrain_1b.train(pretrain_1b.parser().parse_args(args))
        return torch.load(path, weights_only=True, map_location="cpu")

    def test_cli_prepares_and_trains_new_format_with_exact_resume(self) -> None:
        with patch.object(sys, "argv", [
            "prepare_1b", "--input", str(self.source), "--out", str(self.data), "--vocab-size", "288",
        ]), redirect_stdout(io.StringIO()) as output:
            prepare_1b.main()
        report = json.loads(output.getvalue())
        self.assertEqual(report["format"], V2)
        tokenizer, splits, digest = pretrain_1b.load_dataset(self.data, 32)
        self.assertEqual(tokenizer.version, 3)
        ids = splits["train"].tolist()
        self.assertEqual(ids.count(tokenizer.bos_token_id), 9)
        self.assertEqual(ids.count(tokenizer.eos_token_id), 9)
        self.assertNotIn(tokenizer.special_token_ids["<tool_result>"], ids)
        self.assertIn("<bos> <tool_result>", tokenizer.decode(ids, skip_special_tokens=True))
        initial = self._run("resume", 1)
        resumed = self._run("resume", 3, resume=True)
        full = self._run("full", 3)
        settings = resumed["training"]["settings"]
        self.assertEqual(settings["dataset_fingerprint"], digest)
        self.assertTrue(settings["document_isolation"])
        self.assertFalse(torch.equal(initial["model"]["token_embedding.weight"], resumed["model"]["token_embedding.weight"]))
        for name, parameter in full["model"].items():
            self.assertTrue(torch.equal(parameter, resumed["model"][name]), name)
        _, restored = load_checkpoint(self.root / "resume.pt", "cpu")
        self.assertEqual(restored.state(), tokenizer.state())

    def test_old_objective_is_retained_only_for_the_original_legacy_stream(self) -> None:
        prepare_1b.prepare(self.source, self.data, 280, 4096, tokenizer_version=1, stream_format=V1)
        state = self._run("old", 1)
        # A legacy trainer did not store an isolation flag. Reproduce its
        # checkpoint shape and ensure resuming selects the original objective.
        del state["training"]["settings"]["document_isolation"]
        # All positions in unsegmented windows count equally, even when
        # resuming a checkpoint that explicitly requests token weighting.
        torch.save(state, self.root / "old.pt")
        with patch.object(pretrain_1b, "packed_batch", side_effect=AssertionError("Unexpected isolation")):
            weighted = self._run("old", 2, resume=True)
        del state["training"]["settings"]["loss_normalization"]
        torch.save(state, self.root / "old.pt")
        with patch.object(pretrain_1b, "packed_batch", side_effect=AssertionError("Wrong training objective")):
            result = self._run("old", 2, resume=True)
        self.assertNotIn("document_isolation", result["training"]["settings"])
        self.assertNotIn("loss_normalization", result["training"]["settings"])
        torch.testing.assert_close(result["model"], weighted["model"], rtol=0, atol=0)
        target = self.root / "widened"
        migrate(self.data, target)
        self.data = target
        with self.assertRaisesRegex(ValueError, "matching native checkpoint"):
            self._run("old", 3, resume=True)

    def test_full_window_marks_bos_including_last_target_and_singletons_are_scorable(self) -> None:
        rng = torch.Generator().manual_seed(44)
        sequence = torch.tensor([21, 22, 20, 23, 22, 20], dtype=torch.int32)
        device = torch.device("cpu")
        x, y, docs = pretrain_1b.packed_batch(sequence, 5, 1, rng, device, 20)
        self.assertEqual(x.tolist(), [[21, 22, 20, 23, 22]])
        self.assertEqual(y.tolist(), [[22, 20, 23, 22, 20]])
        self.assertEqual(docs.tolist(), [[0, 0, 1, 1, 1, 2]])
        _, y, docs = pretrain_1b.packed_batch(sequence, 1, 50, rng, device, 20)
        self.assertFalse(y.eq(20).any())
        self.assertTrue(torch.equal(docs[:, 0], docs[:, 1]))

    def test_mmap_rejects_wrong_endianness(self) -> None:
        with patch.object(sys, "byteorder", "big"), self.assertRaisesRegex(ValueError, "little-endian"):
            pretrain_1b.load_dataset(self.data, 4)

    def test_benchmark_uses_training_only_and_checks_held_out_probes(self) -> None:
        fitted = bench.fit(288, [self.source], 4096)
        prepare_1b.prepare(self.source, self.data, 288, 4096, tokenizer_version=2)
        trained, _, _ = pretrain_1b.load_dataset(self.data, 32)
        self.assertEqual(fitted.state(), trained.state())
        with self.source.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(_record("leak", bench.PROBES["science"])) + "\n")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            bench.fit(288, [self.source], 4096)

    def test_benchmark_reproduces_vocabulary_and_rejects_false_parity(self) -> None:
        report = bench.benchmark([300, 360], [], 4096, 1, False)
        self.assertEqual(report["training"], "synthetic_identifier_stress")
        self.assertEqual([x["vocab_size"] for x in report["results"]], [300, 360])
        first = report["results"][0]
        self.assertEqual(report["results"][1]["tokenizer_sha256"], bench.measure(
            bench.fit(360, [], 4096), repeats=1, rust=False,
        )["tokenizer_sha256"])
        self.assertEqual(first["domains"].keys(), bench.PROBES.keys())
        with self.assertRaisesRegex(ValueError, "different token IDs"):
            bench._speed(lambda _: [4], "x", [5], 1)
        for sizes in ([260], [131073], [300, 300], []):
            with self.subTest(sizes=sizes), self.assertRaises(ValueError):
                bench.benchmark(sizes, [], 4096, 1, False)
