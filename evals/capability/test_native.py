"""Offline checks for native capability evidence. No user checkpoints or prompts."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from backend.medha_brain import StubBrain
from evals.capability import __main__ as cli
from evals.capability.bank import load_tasks
from evals.capability.compare import compare
from evals.capability.inference import CheckpointError, NativeCheckpoint
from evals.capability.runner import benchmark_digest, make_brain, run_suite, validate_evidence, write_report
from scripts import bench_serving

DIGEST = "a" * 64
TASK = {"id": "example", "category": "coding", "checker": "exact_match", "prompt": "test", "expected": "A"}


def _brain(digest: str = DIGEST) -> NativeCheckpoint:
    brain = NativeCheckpoint(digest)
    brain.budget = SimpleNamespace(window=320, output=64)
    brain.receipt = {"format": "unified", "device": "cpu", "science_planner": True,
                     "pinned": True, "checkpoint_sha256": digest, "kv_cache_storage_dtype": "none"}
    brain.sampling = {"top_k": 1}
    brain.fit = lambda _, system, question, history, blocks: (
        [{"role": "system", "content": system}, {"role": "user", "content": question}], set())
    brain.generate = Mock(return_value=("A", 20, 7, digest))
    return brain


class EvidenceTests(unittest.TestCase):
    def test_native_digest_covers_cpu_and_pointer_implementations(self):
        original = Path.read_text
        baseline = benchmark_digest([TASK], {}, native=True)
        remote = benchmark_digest([TASK], {}, native=False)
        for source in ("cpu_decode.py", "field_pointer.py", "span_pointer.py", "word_pointer.py"):
            def changed(path, *args, **kwargs):
                text = original(path, *args, **kwargs)
                return text + "\n# change" if path.name == source else text

            with self.subTest(source=source), patch.object(Path, "read_text", changed):
                self.assertNotEqual(benchmark_digest([TASK], {}, native=True), baseline)
                self.assertEqual(benchmark_digest([TASK], {}, native=False), remote)

    def test_multi_turn_counts_actual_ids_and_discloses_lost_history(self):
        brain = _brain()
        task = dict(TASK, checker="multi_turn", turns=["first", "second", "third"])
        report = run_suite(brain, [task])
        row = report["results"][0]
        self.assertEqual(row["checkpoint_sha256"], DIGEST)
        self.assertEqual((row["generated_ids"], row["input_ids"], row["turns_answered"]), (21, 60, 3))
        self.assertEqual(row["turns_with_history_trimmed"], 2)
        self.assertEqual(report["generation"]["max_tokens"], 64)
        self.assertNotIn("estimated_tokens_per_second", row)
        self.assertNotIn("temperature", report["generation"])
        self.assertFalse(row["passed"])
        self.assertIn("omitted earlier turns", row["checker_note"])
        self.assertEqual(brain.generate.call_args.kwargs["max_tokens"], 64)
        self.assertEqual(report["benchmark_sha256"], run_suite(_brain("b" * 64), [task])["benchmark_sha256"])
        brain.budget.output = 48
        self.assertNotEqual(report["benchmark_sha256"], run_suite(brain, [task])["benchmark_sha256"])

    def test_retention_credit_requires_the_complete_history(self):
        brain = _brain()
        brain.fit = lambda _, system, question, history, blocks: (
            [{"role": "system", "content": system}, *history, {"role": "user", "content": question}], set())
        task = dict(TASK, checker="multi_turn", turns=["first", "second", "third"])
        row = run_suite(brain, [task])["results"][0]
        self.assertEqual(row["turns_with_history_trimmed"], 0)
        self.assertTrue(row["passed"])

        with patch("evals.capability.runner.check_answer", return_value=(False, "")):
            report = dict(run_suite(_brain()), provider="medha")
        validate_evidence(report)
        item = next(r for r in report["results"] if r["category"] == "multi_turn")
        for value in (None, True, -1, item["turns_answered"]):
            item["turns_with_history_trimmed"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "history evidence"):
                validate_evidence(report)
        item.update(turns_with_history_trimmed=1, passed=True)
        with self.assertRaisesRegex(ValueError, "history evidence"):
            validate_evidence(report)

    def test_counts_repeated_answers_without_storing_them(self):
        report = run_suite(StubBrain("same private text"), [TASK, dict(TASK, id="two")])
        self.assertNotIn("same private text", json.dumps(report))
        self.assertEqual(report["final_answers"], {"count": 2, "distinct": 1, "most_frequent_count": 2})

    def test_review_outputs_are_private_and_spreadsheet_text(self):
        task = dict(TASK, category="summarise_rewrite_translate", prompt="private question")
        report = run_suite(StubBrain("  =1+2"), [task])
        with tempfile.TemporaryDirectory() as directory:
            target = write_report("local", Path(directory) / "run", report)
            metrics = (target / "metrics.json").read_text("utf-8")
            self.assertNotIn("private question", metrics)
            self.assertNotIn("=1+2", metrics)
            self.assertEqual(json.loads(metrics)["review_sample_count"], 1)
            with (target / "human_review.csv").open(encoding="utf-8", newline="") as file:
                self.assertTrue(next(csv.DictReader(file))["model_output"].startswith("'"))

    def test_identity_change_invalidates_run_even_on_intermediate_turn(self):
        brain = _brain()
        brain.generate.side_effect = [("A", 1, 1, DIGEST), ("B", 1, 1, "b" * 64), ("A", 1, 1, DIGEST)]
        with self.assertRaises(CheckpointError):
            run_suite(brain, [dict(TASK, checker="multi_turn", turns=["1", "2", "3"])])
        self.assertEqual(brain.generate.call_count, 2)

    def test_empty_responses_and_missing_workers_are_unscored(self):
        brain = _brain()
        brain.generate.return_value = ("  ", 20, 2, DIGEST)
        row = run_suite(brain, [dict(TASK, expected="")])["results"][0]
        self.assertFalse(row["passed"])
        self.assertIsNone(row["checkpoint_sha256"])
        self.assertIsNone(row["time_to_first_token_seconds"])
        with patch("evals.capability.runner.check_answer", return_value=(False, "Python worker unavailable: local")):
            report = run_suite(_brain(), [TASK])
        self.assertEqual(report["unscored"], 1)
        self.assertEqual(report["results"][0]["error_type"], "WorkerUnavailable")

    def test_serving_uses_real_token_count_and_returns_nonzero_on_empty_response(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory, "timings.json")
            args = ["--out", str(output), "--brain", "medha", "--model", "local", "--requests-per-worker", "1"]
            brain = _brain()
            with patch.object(bench_serving, "make_brain", return_value=brain), patch.object(brain, "warmup"):
                self.assertEqual(bench_serving.main(args), 0)
            data = json.loads(output.read_text("utf-8"))
            self.assertEqual(data["native"]["checkpoint_sha256"], DIGEST)
            self.assertEqual(data["concurrency"]["4"]["total_output_tokens"], 28)
            self.assertNotIn("answer", data)
            with patch.object(bench_serving, "make_brain", return_value=StubBrain("  ")):
                self.assertEqual(bench_serving.main(args), 1)
            row = json.loads(output.read_text("utf-8"))["concurrency"]["4"]
            self.assertEqual(row["errors"], 4)
            self.assertIsNone(row["time_to_first_token_p95_seconds"])

    def test_gates_require_pin_both_workers_and_complete_bank(self):
        args = ["--model", "fixture", "--out", "unused", "--checkpoint-gate", "--brain", "medha"]
        with patch.object(cli, "make_brain") as build, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.main(args)
            with patch.object(cli, "_worker_failures", return_value=["offline"]):
                self.assertEqual(cli.main(args + ["--checkpoint-sha256", DIGEST]), 2)
            build.assert_not_called()
        with tempfile.TemporaryDirectory() as directory:
            report = run_suite(_brain(), [TASK])
            report["provider"] = "medha"
            write_report("one", Path(directory) / "one", report, checkpoint_gate=True)
            self.assertNotIn("release_gate", report)
            self.assertIn("Expected the complete starter task bank", report["checkpoint_gate"]["failures"])
            self.assertNotIn("one (", Path(directory, "comparison.md").read_text("utf-8"))
        with self.assertRaises(CheckpointError):
            make_brain("stub", "fixture", checkpoint_sha256=DIGEST)
        with self.assertRaises(CheckpointError):
            make_brain("medha", "fixture", checkpoint_sha256="invalid")

    def test_comparison_rejects_relabelled_mixed_and_unpinned_weights(self):
        def report(name, digest):
            with patch("evals.capability.runner.check_answer", return_value=(False, "")):
                return dict(run_suite(_brain(digest)), model=name,
                            provider="medha", checkpoint_gate={"passed": False})

        left = report("candidate", DIGEST)
        with self.assertRaises(ValueError):
            compare(left, report("alias", DIGEST))
        right = report("baseline", "b" * 64)
        self.assertEqual(compare(left, right)["overall"]["ties"], len(load_tasks()))
        right["native"]["pinned"] = False
        with self.assertRaises(ValueError):
            compare(left, right)
        right["native"]["pinned"] = True
        right["results"][0]["checkpoint_sha256"] = DIGEST
        with self.assertRaises(ValueError):
            compare(left, right)


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("dotenv"), "native dependencies")
class LocalFileTests(unittest.TestCase):
    def test_pin_before_load_and_identity_during_load(self):
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "backend"), *sys.path]):
            from app.services import native_model
        from medha_local_llm.model import MedhaTransformer, ModelConfig, save_checkpoint
        from medha_local_llm.tokenizer import ByteBPETokenizer

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "private.pt")
            tokenizer = ByteBPETokenizer()
            net = MedhaTransformer(ModelConfig(vocab_size=tokenizer.vocab_size, n_embed=32, n_heads=4, n_layers=1))
            save_checkpoint(path, net, tokenizer)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            settings = replace(native_model.settings, native_checkpoint=str(path), native_device="cpu",
                               native_format="decoder", native_max_tokens=4)
            with patch.multiple(native_model, settings=settings, _identity=None, _loaded=None, _metadata={}):
                with patch.object(native_model, "verify_native") as verify, self.assertRaises(CheckpointError):
                    NativeCheckpoint(DIGEST).warmup()
                verify.assert_not_called()
                with patch.object(native_model, "_file_identity", side_effect=[("before",), ("after",)]):
                    with self.assertRaises(CheckpointError):
                        NativeCheckpoint(digest).warmup()
                self.assertIsNone(native_model._loaded)
                brain = make_brain("medha", "label", checkpoint_sha256=digest)
                brain.warmup()
                self.assertEqual(brain.receipt["checkpoint_sha256"], digest)
                self.assertEqual(brain.receipt["parameters"], sum(p.numel() for p in net.parameters()))
                self.assertNotIn("private.pt", json.dumps(brain.receipt))
