import json
import tempfile
import unittest
from pathlib import Path

from medha_local_llm.prepare_1b import prepare
from medha_local_llm.pretrain_1b import parser, train


def row(record_id, split, text):
    return {
        "schema_version": "1.0.0",
        "record_id": record_id,
        "dataset_split": split,
        "text": text,
        "provenance": {
            "source_dataset": "synthetic-telemetry-fixture",
            "underlying_license": "test fixture",
            "usage_status": "approved",
        },
    }


class PretrainingTelemetryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        source = self.root / "approved.jsonl"
        source.write_text(
            json.dumps(row("train", "train", "native model training telemetry " * 40)) + "\n"
            + json.dumps(row("validation", "validation", "validation loss engineering " * 40)) + "\n",
            encoding="utf-8",
        )
        self.data = self.root / "tokens"
        prepare(source, self.data, vocab_size=270, sample_bytes=4096, tokenizer_version=1)

    def run_tiny(self, checkpoint, metrics, steps, *, resume=None):
        args = [
            "--data", str(self.data),
            "--checkpoint", str(checkpoint),
            "--preset", "tiny",
            "--device", "cpu",
            "--sequence", "8",
            "--micro-batch", "1",
            "--accumulate", "2",
            "--warmup", "1",
            "--schedule-steps", "4",
            "--save-every", "1",
            "--eval-batches", "1",
            "--steps", str(steps),
            "--metrics-out", str(metrics),
        ]
        if resume is not None:
            args.extend(["--resume", str(resume)])
        return train(parser().parse_args(args))

    def read_events(self, path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def test_writes_run_step_checkpoint_and_completion_events(self):
        checkpoint = self.root / "native.pt"
        metrics = self.root / "metrics.jsonl"
        history = self.run_tiny(checkpoint, metrics, 2)
        events = self.read_events(metrics)
        self.assertEqual([event["event"] for event in events],
                         ["run_started", "checkpoint_metrics", "checkpoint_metrics", "run_completed"])
        started = events[0]
        self.assertEqual(started["preset"], "tiny")
        self.assertEqual(started["starting_step"], 0)
        self.assertEqual(started["parameter_count"], 39_520)
        self.assertEqual(len(started["dataset_fingerprint"]), 64)
        self.assertEqual(len(started["train_sha256"]), 64)
        self.assertEqual(len(started["validation_sha256"]), 64)
        self.assertEqual(started["device"]["device_type"], "cpu")
        row = events[1]
        for key in (
            "train_loss", "validation_loss", "tokens_seen", "run_tokens_seen", "step_seconds",
            "tokens_per_second", "run_average_tokens_per_second", "batch_prepare_seconds",
            "validation_seconds", "checkpoint_seconds", "checkpoint_bytes",
        ):
            self.assertIn(key, row)
        self.assertGreater(row["tokens_per_second"], 0)
        self.assertGreater(row["checkpoint_bytes"], 0)
        self.assertEqual(history[-1]["step"], 2)
        completed = events[-1]
        self.assertEqual(completed["last_completed_step"], 2)
        self.assertEqual(completed["last_checkpoint_step"], 2)
        self.assertEqual(completed["steps_completed_this_invocation"], 2)
        self.assertEqual(completed["run_tokens_seen"], 32)

    def test_resume_starts_a_new_telemetry_segment_with_absolute_step(self):
        checkpoint = self.root / "resume.pt"
        first_metrics = self.root / "first.jsonl"
        second_metrics = self.root / "resumed.jsonl"
        self.run_tiny(checkpoint, first_metrics, 1)
        self.run_tiny(checkpoint, second_metrics, 2, resume=checkpoint)
        events = self.read_events(second_metrics)
        self.assertEqual(events[0]["starting_step"], 1)
        self.assertEqual(events[0]["target_step"], 2)
        self.assertEqual(events[1]["step"], 2)
        self.assertEqual(events[1]["tokens_seen"], 32)
        self.assertEqual(events[-1]["steps_completed_this_invocation"], 1)
        self.assertEqual(events[-1]["run_tokens_seen"], 16)

    def test_refuses_to_overwrite_existing_metrics(self):
        checkpoint = self.root / "native.pt"
        metrics = self.root / "existing.jsonl"
        metrics.write_text('{"event":"preserve-me"}\n', encoding="utf-8")
        before = metrics.read_bytes()
        with self.assertRaisesRegex(ValueError, "never overwritten"):
            self.run_tiny(checkpoint, metrics, 1)
        self.assertEqual(metrics.read_bytes(), before)
        self.assertFalse(checkpoint.exists())


if __name__ == "__main__":
    unittest.main()
