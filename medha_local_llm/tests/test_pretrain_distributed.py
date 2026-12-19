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
from medha_local_llm.token_stream import V1, V2
from medha_local_llm.tokenizer import BYTE_VOCAB_SIZE, special_tokens


def restart_corpus(root: Path, version: int) -> Path:
    # Byte-only fixtures keep documents short and put real boundaries in
    # every window without assuming the sample supports arbitrary BPE merges.
    source = root / "corpus.jsonl"
    docs = [row(f"{split}-{i}", split, prefix + str(i)) for i in range(16)
            for split, prefix in (("train", "V"), ("validation", "M"))]
    source.write_text("".join(json.dumps(doc) + "\n" for doc in docs), encoding="utf-8")
    corpus = root / "tokens"
    size = BYTE_VOCAB_SIZE + len(special_tokens(version))
    prepare(source, corpus, size, 4096, tokenizer_version=version, stream_format=V2 if version == 2 else V1)
    return corpus


class RestartCorpusTests(unittest.TestCase):
    def test_every_restart_window_contains_scored_and_excluded_labels(self):
        from medha_local_llm.pretrain_1b import load_dataset

        for version in (1, 2):
            with self.subTest(version=version), tempfile.TemporaryDirectory() as directory:
                path = restart_corpus(Path(directory), version)
                tokenizer, streams, _ = load_dataset(path, 8)
                for tokens in streams.values():
                    labels = tokens.unfold(0, 9, 1)[:, 1:]
                    counts = labels.ne(tokenizer.bos_token_id).sum(dim=1)
                    self.assertTrue(((counts > 0) & (counts < 8)).all().item())



@unittest.skipUnless(dist.is_gloo_available(), "requires two local Gloo ranks")
class DistributedTrainingTests(unittest.TestCase):
    def test_resume_matches_uninterrupted_model_and_optimizer(self):
        self.check_restart(world_size=2)

    def test_resume_matches_with_data_tensor_and_pipeline_parallelism(self):
        self.check_restart(world_size=8, model_parallel=True)

    def check_restart(self, world_size: int, model_parallel: bool = False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = restart_corpus(root, 2 if model_parallel else 1)
            command = [
                sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={world_size}",
                "--module", "medha_local_llm.pretrain_distributed", "--device", "cpu", "--data", str(corpus),
                "--warmup", "1", "--schedule-steps", "4", "--sequence", "8", "--micro-batch", "1",
                "--accumulate", "2", "--eval-batches", "1", "--save-every", "2",
            ]
            if model_parallel:
                command += ["--tensor-parallel", "2", "--pipeline-parallel", "2"]

            def launch(checkpoints: Path, steps: int, *extra: str) -> list[dict]:
                result = subprocess.run(
                    [*command, "--checkpoint", str(checkpoints), "--steps", str(steps), *extra],
                    cwd=Path(__file__).resolve().parents[2],
                    env={**os.environ, "OMP_NUM_THREADS": "1"}, capture_output=True, text=True, timeout=180,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                return [json.loads(line) for line in result.stdout.splitlines()]

            resumed = root / "resumed"
            first = launch(resumed, 2)
            self.assertEqual(first[0]["world_size"], world_size)
            self.assertEqual(first[0]["data_parallel"], 2)
            self.assertEqual(first[-1]["tokens_seen"], 64)
            self.assertTrue(first[0]["document_isolation"])
            self.assertEqual(first[0]["loss_normalization"], "valid_tokens")
            self.assertTrue(0 < first[-1]["scored_tokens_this_step"] < 32)
            self.assertTrue(0 < first[-1]["validation_scored_tokens"] < 16)
            published = resumed / "step-000000000002"
            before = (published / "run.json").read_bytes()
            self.assertTrue(json.loads(before)["document_isolation"])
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
            pairs = [tuple(states)]
            if model_parallel:
                self.assertEqual(set(states[0]), {"stage-0000", "stage-0001"})
                self.assertEqual(states[0].keys(), states[1].keys())
                pairs = [(states[0][section], states[1][section]) for section in states[0]]
                for state in states:
                    torch.testing.assert_close(state["stage-0000"]["model"]["token_embedding.weight"],
                                               state["stage-0001"]["model"]["lm_head.weight"], rtol=0, atol=0)
            for actual, expected in pairs:
                self.assertTrue(actual["optimizer"]["state"])
                self.assertEqual(actual["optimizer"]["param_groups"], expected["optimizer"]["param_groups"])
                torch.testing.assert_close(actual["model"], expected["model"], rtol=0, atol=0)
                torch.testing.assert_close(actual["optimizer"]["state"], expected["optimizer"]["state"], rtol=0, atol=0)
