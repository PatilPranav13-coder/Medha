"""Verify head-to-head collection from a real two-process native checkpoint, offline."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh

from evals.research_comparison import native_collect as native
from evals.research_comparison.protocol import request
from medha_local_llm.model import ModelConfig
from medha_local_llm.sharded_checkpoint import save_checkpoint
from medha_local_llm.sharded_model import build_sharded_model
from medha_local_llm.tokenizer import ByteBPETokenizer


def packets() -> list[dict]:
    return [request({"id": name, "prompt": text, "evidence": [{"id": "E1", "text": "fixture"}]}, 25, 2)
            for name, text in (("sample", "Explain the observation."), ("long", "X" * 1024))]


def fixture_config() -> ModelConfig:
    return ModelConfig(vocab_size=ByteBPETokenizer().vocab_size, block_size=1024, n_embed=16,
                       n_layers=1, n_heads=4, n_kv_heads=2, dropout=0.0)


def worker(rank: int, directory: str) -> None:
    if sys.platform.startswith("linux"):
        os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.set_num_threads(1)
    root = Path(directory)
    device = torch.device("cpu")
    dist.init_process_group("gloo", store=dist.FileStore(str(root / "rendezvous"), 2), rank=rank,
                            world_size=2, timeout=timedelta(seconds=90))
    try:
        config = fixture_config()
        model = build_sharded_model(config, init_device_mesh("cpu", (2,)), seed=7, mixed_precision=False)
        parameters = sum(param.numel() for param in model.parameters())
        native_manifest = (root / "manifest.json").read_bytes()
        settings = {"algorithm": "medha-dense-fsdp2-adamw-v1", "config": asdict(config), "seed": 7,
                    "corpus_sha256": hashlib.sha256(native_manifest).hexdigest(), "world_size": 2}
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, foreach=False)
        sample = torch.tensor([[4, 7, 13]])
        model(sample, sample)[1].backward()
        optimizer.step()
        # Give the saved fixture an independently predictable completion. The output
        # head shares this embedding, so the greedy token after either assistant or A is A.
        with torch.no_grad():
            for _, param in model.named_parameters():
                local = param.to_local()
                local.fill_(1 if local.ndim == 1 else 0)
            shard = model.token_embedding.weight.to_local()
            start = rank * ((config.vocab_size + 1) // 2)
            for index, value in ((ByteBPETokenizer().special_token_ids["<assistant>"], 1), (ord("A"), 2)):
                if start <= index < start + shard.shape[0]:
                    shard[index - start].fill_(value)
        ckpt = root / "step"
        save_checkpoint(ckpt, model, optimizer, step=1, settings=settings)
        with patch("torch.optim.AdamW", side_effect=AssertionError("inference tried to allocate AdamW")):
            attempted, failed = native.collect(root / "requests.jsonl", ckpt, root, root / "answers.jsonl",
                                               device, config, parameters)
        if (attempted, failed) != (2, 1):
            raise AssertionError((attempted, failed))
        try:
            native.collect(root / "requests.jsonl", ckpt, root, root / "answers.jsonl", device, config, parameters)
        except ValueError:
            pass
        else:
            raise AssertionError("Existing responses were overwritten.")
    finally:
        dist.destroy_process_group()


class NativeCollectionTests(unittest.TestCase):
    def test_distributed_weight_only_restore_and_joint_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer = ByteBPETokenizer()
            raw = json.dumps(tokenizer.state()).encode()
            (root / "tokenizer.json").write_bytes(raw)
            (root / "manifest.json").write_text(json.dumps({"format": "medha-token-stream-i16le-v1",
                    "vocab_size": tokenizer.vocab_size, "tokenizer_sha256": hashlib.sha256(raw).hexdigest()}),
                    encoding="utf-8")
            study = packets()
            (root / "requests.jsonl").write_text("".join(json.dumps(p) + "\n" for p in study), encoding="utf-8")
            mp.spawn(worker, args=(directory,), nprocs=2, join=True)
            result = [json.loads(line) for line in (root / "answers.jsonl").read_bytes().splitlines()]
            self.assertEqual(result[0], {"answer": "AA", "error": None, "id": "sample", "output_tokens": 2,
                                         "request_sha256": study[0]["request_sha256"]})
            self.assertEqual(result[1]["error"], "context_overflow")
            self.assertIsNone(result[1]["answer"])
            receipt = json.loads((root / "answers.jsonl.run.json").read_bytes())
            checksum = hashlib.sha256((root / "step" / "complete.json").read_bytes()).hexdigest()
            self.assertEqual(receipt["requested_and_verified_response_model"], f"medha-dcp-sha256:{checksum}")
            self.assertEqual(receipt["checkpoint_step"], 1)
            self.assertEqual(receipt["world_size"], 2)
            (root / "tokenizer.json").write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "tokenizer"):
                native.inputs(root / "requests.jsonl", root / "step", root, fixture_config(), 2)

    def test_eos_and_nonfinite_scores_have_distinct_outcomes(self):
        tokenizer = ByteBPETokenizer()
        case = packets()[0]

        class Script:
            config = SimpleNamespace(block_size=1024)

            def __init__(self, bad: bool):
                self.steps = 0
                self.bad = bad

            def __call__(self, tokens, **kwargs):
                logits = torch.zeros(1, 1, tokenizer.vocab_size)
                index = tokenizer.eos_token_id if self.steps else ord("B")
                logits[0, 0, index] = float("nan") if self.bad else 1.0
                self.steps += 1
                return logits, None, ()

        with patch.object(dist, "get_rank", return_value=0), patch.object(dist, "broadcast"):
            self.assertEqual(native.greedy(Script(False), tokenizer, case, torch.device("cpu")), ("B", 2, None))
            self.assertEqual(native.greedy(Script(True), tokenizer, case, torch.device("cpu")),
                             (None, 0, "nonfinite_logits"))
