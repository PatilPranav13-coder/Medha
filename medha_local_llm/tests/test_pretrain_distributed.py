import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

from medha_local_llm.prepare_1b import prepare
from medha_local_llm.tests.test_pretrain_1b import row


@unittest.skipUnless(dist.is_gloo_available(), "requires two local Gloo ranks")
class DistributedTrainingTests(unittest.TestCase):
    def test_resume_matches_uninterrupted_model_and_optimizer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "corpus.jsonl"
            docs = [
                row("train-a", "train", "Measure voltage across the circuit and record the current. " * 20),
                row("validation-a", "validation", "Mass divided by volume gives density. " * 20),
            ]
            source.write_text("".join(json.dumps(doc) + "\n" for doc in docs), encoding="utf-8")
            corpus = root / "tokens"
            prepare(source, corpus, 270, 4096)
            command = [
                sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
                "--module", "medha_local_llm.pretrain_distributed", "--device", "cpu", "--data", str(corpus),
                "--warmup", "1", "--schedule-steps", "4", "--sequence", "8", "--micro-batch", "1",
                "--accumulate", "2", "--eval-batches", "1", "--save-every", "2",
            ]

            def launch(checkpoints: Path, steps: int, *extra: str) -> list[dict]:
                result = subprocess.run(
                    [*command, "--checkpoint", str(checkpoints), "--steps", str(steps), *extra],
                    cwd=Path(__file__).resolve().parents[2],
                    env={**os.environ, "OMP_NUM_THREADS": "1"}, capture_output=True, text=True, timeout=100,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                return [json.loads(line) for line in result.stdout.splitlines()]

            resumed = root / "resumed"
            first = launch(resumed, 2)
            self.assertEqual(first[0]["world_size"], 2)
            self.assertEqual(first[-1]["tokens_seen"], 64)
            published = resumed / "step-000000000002"
            before = (published / "run.json").read_bytes()
            interrupted = resumed / ".step-000000000004.partial-fixture"
            interrupted.mkdir()
            (interrupted / "incomplete-shard").touch()
            continued = launch(resumed, 4, "--resume", str(published))
            self.assertEqual(continued[0]["starting_step"], 2)
            self.assertEqual(continued[-1]["tokens_seen"], 128)
            self.assertEqual((published / "run.json").read_bytes(), before)

            full = root / "full"
            uninterrupted = launch(full, 4)
            self.assertEqual(continued[-1]["validation_loss"], uninterrupted[-1]["validation_loss"])
            states = []
            for label, checkpoints in (("resumed", resumed), ("full", full)):
                exported = root / f"{label}.pt"
                dcp_to_torch_save(checkpoints / "step-000000000004", exported)
                states.append(torch.load(exported, weights_only=True))
            self.assertTrue(states[0]["optimizer"]["state"])
            self.assertEqual(states[0]["optimizer"]["param_groups"], states[1]["optimizer"]["param_groups"])
            torch.testing.assert_close(states[0]["model"], states[1]["model"], rtol=0, atol=0)
            torch.testing.assert_close(states[0]["optimizer"]["state"], states[1]["optimizer"]["state"], rtol=0, atol=0)
