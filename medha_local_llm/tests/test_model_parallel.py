import os
import subprocess
import sys
import unittest
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor

from medha_local_llm.model import MedhaTransformer, ModelConfig
from medha_local_llm.model_parallel import DecoderStage, build_stage, partition, training_schedule
from medha_local_llm.research_1t import trillion_config, verify_size


def full(tensor: torch.Tensor) -> torch.Tensor:
    detached = tensor.detach()
    return detached.full_tensor() if isinstance(detached, DTensor) else detached


def worker() -> None:
    dist.init_process_group("gloo")
    try:
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("pp", "tp"))
        device = torch.device("cpu")
        config = ModelConfig(vocab_size=64, block_size=8, n_embed=32, n_heads=4, n_kv_heads=2, n_layers=4, dropout=0.0)
        stage = build_stage(config, mesh, device, 42)
        stage.gradient_checkpointing = True
        group = mesh.get_group("pp")
        tensors = {name: full(p) for name, p in stage.named_parameters()}
        peers = [None, None]
        dist.all_gather_object(peers, tensors, group)
        weights = peers[0] | peers[1]
        torch.testing.assert_close(weights["lm_head.weight"], weights["token_embedding.weight"], rtol=0, atol=0)
        reference = MedhaTransformer(config)
        reference.load_state_dict(weights)
        schedule = training_schedule(stage, group, device, chunks=3)
        split_opt = torch.optim.AdamW(stage.parameters(), lr=0.001, foreach=False)
        ref_opt = torch.optim.AdamW(reference.parameters(), lr=0.001, foreach=False)
        for update in range(2):
            tokens = (torch.arange(24).reshape(3, 8) + update * 13) % config.vocab_size
            targets = (tokens + 1) % config.vocab_size
            split_opt.zero_grad()
            ref_opt.zero_grad()
            logits, loss = reference(tokens, targets)
            loss.backward()
            if stage.first:
                schedule.step(tokens)
            else:
                losses = []
                result = schedule.step(target=targets, losses=losses)
                torch.testing.assert_close(result, logits, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(torch.stack(losses).mean(), loss)
            stage.sum_tied_gradients(group)
            dense = dict(reference.named_parameters())
            for name, parameter in stage.named_parameters():
                key = "token_embedding.weight" if name == "lm_head.weight" else name
                torch.testing.assert_close(full(parameter.grad), dense[key].grad, rtol=1e-4, atol=1e-6, msg=name)
            split_opt.step()
            ref_opt.step()
            for name, parameter in stage.named_parameters():
                key = "token_embedding.weight" if name == "lm_head.weight" else name
                torch.testing.assert_close(full(parameter), dense[key], rtol=1e-4, atol=1e-6, msg=name)
    finally:
        dist.destroy_process_group()


class ModelParallelTests(unittest.TestCase):
    def test_trillion_partition_owns_each_layer_and_counts_one_embedding(self):
        config = trillion_config()
        with torch.device("meta"):
            stages = [DecoderStage(config, stage, 16, 8) for stage in range(16)]
        self.assertEqual([int(layer) for stage in stages for layer in stage.blocks], list(range(config.n_layers)))
        copies = sum(p.numel() for stage in stages for p in stage.parameters())
        self.assertEqual(copies - stages[0].token_embedding.weight.numel(), verify_size().unique_parameters)
        with self.assertRaisesRegex(ValueError, "head counts"):
            partition(config, 16, 16)
        with self.assertRaisesRegex(ValueError, "layers"):
            partition(config, 8, 3)

    @unittest.skipUnless(dist.is_gloo_available(), "requires four local Gloo ranks")
    def test_two_tensor_ranks_by_two_stages_match_dense_training(self):
        completed = subprocess.run([
            sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=4",
            "--module", "medha_local_llm.tests.test_model_parallel",
        ], cwd=Path(__file__).resolve().parents[2], env={**os.environ, "OMP_NUM_THREADS": "1"},
            text=True, capture_output=True, timeout=110)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)


if __name__ == "__main__":
    worker()
