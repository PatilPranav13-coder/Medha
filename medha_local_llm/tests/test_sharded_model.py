"""Check local shards and compare two local CPU workers with a dense reference."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh

try:
    from medha_local_llm.model import MedhaTransformer, ModelConfig
    from medha_local_llm.sharded_model import build_sharded_model, validate_parameter_coverage
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from medha_local_llm.model import MedhaTransformer, ModelConfig
    from medha_local_llm.sharded_model import build_sharded_model, validate_parameter_coverage


@contextmanager
def fake_mesh(rank: int = 0, size: int = 2):
    from torch.testing._internal.distributed.fake_pg import FakeStore

    dist.init_process_group("fake", store=FakeStore(), rank=rank, world_size=size)
    try:
        yield DeviceMesh("cpu", list(range(size)))
    finally:
        dist.destroy_process_group()


class ShardedModelTests(unittest.TestCase):
    config = ModelConfig(vocab_size=40, block_size=8, n_embed=16, n_heads=4, n_kv_heads=2,
                         n_layers=2, dropout=0.0)

    def test_all_parameters_are_trainable_shards_and_embeddings_stay_tied(self) -> None:
        with fake_mesh() as mesh:
            with torch.device("meta"):
                expected = sum(p.numel() for p in MedhaTransformer(self.config).parameters())
            model = build_sharded_model(self.config, mesh, seed=7)
            self.assertEqual(validate_parameter_coverage(model, expected), expected)
            self.assertIs(model.token_embedding.weight, model.lm_head.weight)
            self.assertEqual(sum(p.to_local().numel() for p in model.parameters()), expected // 2)
            self.assertEqual(list(model.buffers()), [])
            for name, parameter in model.named_parameters():
                local = parameter.to_local()
                self.assertEqual(local.dtype, torch.float32)
                if local.ndim == 1:
                    self.assertTrue(torch.equal(local, torch.ones_like(local)), name)
                else:
                    self.assertGreater(local.std().item(), 0.0, name)
            with self.assertRaisesRegex(ValueError, "Expected"):
                validate_parameter_coverage(model, expected + 1)
            model.norm.weight.requires_grad_(False)
            with self.assertRaisesRegex(ValueError, "frozen"):
                validate_parameter_coverage(model, expected)

    def test_equal_seeds_replay_and_different_ranks_get_distinct_weights(self) -> None:
        def embedding_for(rank: int) -> torch.Tensor:
            with fake_mesh(rank) as mesh:
                model = build_sharded_model(self.config, mesh, seed=17, mixed_precision=False)
                return model.token_embedding.weight.to_local().detach().clone()

        first = embedding_for(0)
        self.assertTrue(torch.equal(first, embedding_for(0)))
        self.assertFalse(torch.equal(first, embedding_for(1)))

    def test_single_rank_rejected_before_materializing_parameters(self) -> None:
        with fake_mesh(size=1) as mesh, patch("medha_local_llm.sharded_model.MedhaTransformer") as constructor:
            with self.assertRaisesRegex(ValueError, "at least two"):
                build_sharded_model(self.config, mesh, seed=1)
            constructor.assert_not_called()

    @unittest.skipUnless(dist.is_gloo_available(), "Local CPU collective fixture requires PyTorch Gloo.")
    def test_two_local_ranks_match_dense_update_and_restart_exactly(self) -> None:
        # A private, empty directory is the only rendezvous. Neither worker joins
        # an external cluster or downloads data. Cap their lifetime on failures.
        env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        if sys.platform.startswith("linux"):
            env["GLOO_SOCKET_IFNAME"] = "lo"
        with tempfile.TemporaryDirectory() as directory:
            for phase in ("baseline", "restart"):
                workers: list[subprocess.Popen] = []
                try:
                    for rank in range(2):
                        command = [sys.executable, str(Path(__file__).resolve()), "--worker",
                                   phase, str(rank), directory]
                        workers.append(subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                                                        stderr=subprocess.STDOUT, text=True, errors="replace"))
                    for worker in workers:
                        output, _ = worker.communicate(timeout=150)
                        self.assertEqual(worker.returncode, 0, output)
                finally:
                    for worker in workers:
                        if worker.poll() is None:
                            worker.kill()
                        worker.communicate()


def _local_state(model: MedhaTransformer, optimizer: torch.optim.AdamW) -> dict[str, torch.Tensor]:
    # Compare both disjoint shards of every weight and both moments. None of
    # these fixture snapshots reconstructs the entire checkpoint onto one rank.
    values = {}
    for name, weight in model.named_parameters():
        state = optimizer.state[weight]
        values[name] = weight.to_local().detach().clone()
        for field in ("exp_avg", "exp_avg_sq"):
            values[f"{name}/{field}"] = state[field].to_local().detach().clone()
        values[f"{name}/step"] = state["step"].detach().clone()
    return values


def _exercise_two_ranks(phase: str, rank: int, directory: Path) -> None:
    from medha_local_llm.pretrain_1t import clip_sharded_gradients
    from medha_local_llm.sharded_checkpoint import load_checkpoint, save_checkpoint

    dist.init_process_group("gloo", store=dist.FileStore(str(directory / f"rendezvous-{phase}"), 2),
                            rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        torch.set_num_threads(1)
        mesh = DeviceMesh("cpu", [0, 1])
        config = ShardedModelTests.config
        baseline = phase == "baseline"
        model = build_sharded_model(config, mesh, seed=17 if baseline else 31, mixed_precision=False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4 if baseline else 0.09, foreach=False)
        tokens = torch.tensor([[1, 4, 6, 2], [3, 2, 7, 0]])
        targets = torch.tensor([[4, 6, 2, 8], [2, 7, 0, 1]])
        path = directory / "step-1"
        settings = {"fixture": "dense-update-v2"}
        if baseline:
            reference = MedhaTransformer(config)
            # Gathering is confined to this 8,400-parameter dense test reference.
            with torch.no_grad():
                for name, param in model.named_parameters():
                    reference.get_parameter(name).copy_(param.full_tensor())
            _, loss = model(tokens[rank:rank + 1], targets[rank:rank + 1])
            _, reference_loss = reference(tokens, targets)
            loss.backward()
            reference_loss.backward()
            for name, param in model.named_parameters():
                torch.testing.assert_close(param.grad.full_tensor(), reference.get_parameter(name).grad,
                                           rtol=0.003, atol=1e-6)
            clip_sharded_gradients(model, torch.device("cpu"), 2)
            torch.nn.utils.clip_grad_norm_(reference.parameters(), max_norm=1.0)
            reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=5e-4, foreach=False)
            optimizer.step()
            reference_optimizer.step()
            for name, param in model.named_parameters():
                torch.testing.assert_close(param.full_tensor(), reference.get_parameter(name), rtol=0.002, atol=2e-6)
            save_checkpoint(path, model, optimizer, step=1, settings=settings)
        else:
            step = load_checkpoint(path, model, optimizer, settings=settings)
            if step != 1 or optimizer.param_groups[0]["lr"] != 5e-4:
                raise AssertionError("Checkpoint failed to restore its step or AdamW configuration.")
        if model.token_embedding.weight is not model.lm_head.weight:
            raise AssertionError("Input embedding and output projection must remain tied.")

        optimizer.zero_grad(set_to_none=True)
        _, loss = model(tokens[rank:rank + 1] + 2, targets[rank:rank + 1] + 2)
        loss.backward()
        clip_sharded_gradients(model, torch.device("cpu"), 2)
        optimizer.step()
        result = _local_state(model, optimizer)
        # Also compare the local loss before the second update. Recreating both
        # processes ensures live Python state cannot make a broken restore pass.
        result["fixture/loss"] = loss.detach()
        reference_path = directory / f"reference-rank-{rank}.pt"
        if baseline:
            torch.save(result, reference_path)
        else:
            expected = torch.load(reference_path, map_location="cpu", weights_only=True)
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        _exercise_two_ranks(sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]))
    else:
        unittest.main()
