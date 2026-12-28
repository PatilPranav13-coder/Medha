"""End-to-end negative control for the native CLI. The fixture must fail every bar."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from evals.capability.bank import load_tasks
from evals.capability.runner import thresholds, validate_evidence

ROOT = Path(__file__).resolve().parents[2]


def _save_control(path: Path) -> tuple[str, int]:
    """Author a deliberately useless two-token decoder without downloading or training."""
    import torch

    from medha_local_llm.model import MedhaTransformer, ModelConfig, save_checkpoint
    from medha_local_llm.tokenizer import ByteBPETokenizer

    tokenizer = ByteBPETokenizer()
    config = ModelConfig(vocab_size=tokenizer.vocab_size, block_size=2048, n_embed=32,
                         n_heads=4, n_layers=1, dropout=0.0, tie_embeddings=False)
    # With no residual updates, the same positive vector reaches the final
    # normalization at every position. Only Z survives the native top-p filter.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        net = MedhaTransformer(config)
        for parameter in net.parameters():
            parameter.zero_()
        net.token_embedding.weight.fill_(1)
        net.norm.weight.fill_(1)
        net.lm_head.weight[tokenizer.encode("Z")[0]].fill_(1)
        save_checkpoint(path, net, tokenizer)
    return hashlib.sha256(path.read_bytes()).hexdigest(), sum(p.numel() for p in net.parameters())


class NativeControlTests(unittest.TestCase):
    def test_pinned_decoder_is_scored_and_rejected_for_all_six_categories(self) -> None:
        # CI installs CPU torch and both pinned workers. Missing prerequisites
        # there must fail the check. Local partial runs can explicitly skip it.
        local = os.environ.get("GITHUB_ACTIONS") != "true"
        if local and (os.environ.get("MEDHA_SKIP_DOCKER_TESTS") == "1" or not shutil.which("docker")):
            self.skipTest("Native gate requires both prepared Docker workers")
        if local and not all(importlib.util.find_spec(name) for name in ("torch", "dotenv")):
            self.skipTest("Native gate requires model and application dependencies")
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory, "negative-control.pt")
            digest, parameters = _save_control(checkpoint)
            out = Path(directory, "negative-control")
            # Isolate settings and cached native state from other tests and any
            # checkpoint configured on the host. Keep the real worker preflight.
            env = {k: v for k, v in os.environ.items() if not k.startswith("MEDHA_")}
            env.update(PYTHON_DOTENV_DISABLED="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       MEDHA_AI_PROVIDER="native", MEDHA_NATIVE_FORMAT="decoder",
                       MEDHA_NATIVE_CHECKPOINT=str(checkpoint), MEDHA_NATIVE_DEVICE="cpu",
                       MEDHA_NATIVE_MAX_TOKENS="2")
            result = subprocess.run(
                [sys.executable, "-m", "evals.capability", "--brain", "medha", "--model", "negative-control",
                 "--checkpoint-gate", "--checkpoint-sha256", digest, "--out", str(out)],
                cwd=ROOT, env=env, capture_output=True, timeout=300,
            )
            if local and result.returncode == 2 and b"worker unavailable:" in result.stderr:
                self.skipTest("Local Docker service or pinned worker image unavailable")
            # An uncaught exception can also exit 1. Require a complete report,
            # and prove that only the six genuine score failures caused rejection.
            self.assertEqual(result.returncode, 1)
            metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
            validate_evidence(metrics)
            self.assertEqual(metrics["provider"], "medha")
            self.assertTrue(metrics["complete_bank"])
            self.assertEqual(metrics["task_count"], 210)
            self.assertEqual(metrics["unscored"], 0)
            self.assertEqual(metrics["native"]["parameters"], parameters)
            self.assertTrue(metrics["native"]["pinned"])
            self.assertEqual(metrics["native"]["checkpoint_sha256"], digest)
            self.assertEqual(metrics["final_answers"], {"count": 210, "distinct": 1, "most_frequent_count": 210})
            self.assertEqual(sum(row["turns_answered"] for row in metrics["results"]), 310)
            for row in metrics["results"]:
                with self.subTest(task=row["id"]):
                    self.assertFalse(row["passed"])
                    self.assertEqual(row["checkpoint_sha256"], digest)
                    self.assertEqual(row["turns_with_history_trimmed"], 0)
                    self.assertEqual(row["generated_ids"], 2 * row["turns_answered"])
            expected = [f"{key} scored 0.0% (required {cut:.1%})" for key, cut in thresholds().items()]
            self.assertEqual(len(expected), 6)
            self.assertEqual(metrics["checkpoint_gate"], {"passed": False, "failures": expected})
            self.assertNotIn("release_gate", metrics)
            self.assertEqual(metrics["review_sample_count"], 30)
            with (out / "human_review.csv").open(encoding="utf-8", newline="") as handle:
                samples = list(csv.DictReader(handle))
            self.assertEqual([sample["task_id"] for sample in samples],
                             [t["id"] for t in load_tasks() if t["category"] == "summarise_rewrite_translate"])
            self.assertEqual({sample["model_output"] for sample in samples}, {"ZZ"})
