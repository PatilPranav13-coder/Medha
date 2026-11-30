"""Exercise two allocated GPUs with a small Medha training and recovery fixture."""
from __future__ import annotations

import argparse
import json
import os
import uuid
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from medha_local_llm.model import MedhaTransformer, ModelConfig
from medha_local_llm.pretrain_1t import clip_sharded_gradients
from medha_local_llm.sharded_checkpoint import load_checkpoint, save_checkpoint
from medha_local_llm.sharded_model import build_sharded_model, validate_parameter_coverage
from medha_local_llm.sharded_storage import verify_shared_directory


FIXTURE = ModelConfig(vocab_size=40, block_size=8, n_embed=16, n_heads=4, n_kv_heads=2, n_layers=2, dropout=0.0)
FIXTURE_PARAMETERS = 8400


def _require_every_rank(condition: bool, device: torch.device, message: str) -> None:
    passed = torch.tensor(int(condition), device=device, dtype=torch.int32)
    dist.all_reduce(passed, op=dist.ReduceOp.MIN)
    if not passed.item():
        raise ValueError(message)


def _local_snapshot(model: MedhaTransformer, optimizer: torch.optim.AdamW) -> dict[str, torch.Tensor]:
    # Clones for this small fixture keep the reference stable across the next
    # optimizer step. The production checkpoint writer streams local shards.
    tensors = {}
    for name, parameter in model.named_parameters():
        states = optimizer.state[parameter]
        tensors[name] = parameter.to_local().detach().clone()
        for field in ("exp_avg", "exp_avg_sq"):
            tensors[f"{name}/{field}"] = states[field].to_local().detach().clone()
        tensors[f"{name}/step"] = states["step"].detach().clone()
    return tensors


def _compare(expected: dict[str, torch.Tensor], actual: dict[str, torch.Tensor], device: torch.device,
             *, rtol: float, atol: float) -> float:
    valid = expected.keys() == actual.keys()
    largest = 0.0
    for name in expected.keys() & actual.keys():
        left, right = expected[name], actual[name]
        if left.shape != right.shape or left.dtype != right.dtype:
            valid = False
            continue
        largest = max(largest, (left - right).abs().max().item())
        valid &= torch.isfinite(right).all().item() and torch.allclose(left, right, rtol=rtol, atol=atol)
    _require_every_rank(valid, device, "A recovered weight, AdamW state or loss differs from the reference.")
    worst = torch.tensor(largest, dtype=torch.float64, device=device)
    dist.all_reduce(worst, op=dist.ReduceOp.MAX)
    return worst.item()


def run_probe(root: Path, device: torch.device) -> dict:
    """Run collectively; the CPU path lets offline Gloo tests exercise the same code."""
    if dist.get_world_size() != 2:
        raise ValueError("The training cluster fixture requires exactly two ranks.")
    use_bf16 = device.type == "cuda"
    if use_bf16:
        _require_every_rank(torch.cuda.is_bf16_supported(including_emulation=False), device,
                            "The training cluster fixture requires native BF16 support on both GPUs.")
    verify_shared_directory(root, device)
    rank = dist.get_rank()
    nonce = torch.tensor(list(uuid.uuid4().bytes), device=device, dtype=torch.uint8)
    dist.broadcast(nonce, src=0)
    directory = root / f"medha-probe-{bytes(nonce.tolist()).hex()}"
    created = True
    if rank == 0:
        try:
            directory.mkdir(mode=0o700)
        except OSError:
            created = False
    _require_every_rank(created, device, "Could not create a fresh private probe directory.")

    mesh = init_device_mesh(device.type, (2,))
    settings = {"fixture": "medha-two-rank-v1", "compute_dtype": "bf16" if use_bf16 else "fp32"}
    checkpoint = directory / "step-00000001"

    def update(model: MedhaTransformer, optimizer: torch.optim.AdamW, step: int) -> torch.Tensor:
        # Distinct, reproducible batches on each rank exercise reduce-scatter.
        tokens = (torch.arange(FIXTURE.block_size + 1, device=device) + rank * 13 + step * 3) % FIXTURE.vocab_size
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            loss = model(tokens[:-1].unsqueeze(0), tokens[1:].unsqueeze(0))[1]
        loss.backward()
        clip_sharded_gradients(model, device, 2)
        optimizer.step()
        return loss.detach()

    baseline = build_sharded_model(FIXTURE, mesh, seed=17, mixed_precision=use_bf16)
    validate_parameter_coverage(baseline, FIXTURE_PARAMETERS)
    optimizer = torch.optim.AdamW(baseline.parameters(), lr=5e-4, foreach=False)
    update(baseline, optimizer, 1)
    first = _local_snapshot(baseline, optimizer)
    save_checkpoint(checkpoint, baseline, optimizer, step=1, settings=settings)
    reference_loss = update(baseline, optimizer, 2)
    expected = _local_snapshot(baseline, optimizer)
    changed = any(not torch.equal(first[name], expected[name]) for name, _ in baseline.named_parameters())
    _require_every_rank(changed, device, "The second baseline step did not update weights on both ranks.")
    expected["fixture/loss"] = reference_loss

    restored = build_sharded_model(FIXTURE, mesh, seed=31, mixed_precision=use_bf16)
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.09, foreach=False)
    step = load_checkpoint(checkpoint, restored, restored_optimizer, settings=settings)
    _require_every_rank(step == 1 and restored_optimizer.param_groups[0]["lr"] == 5e-4, device,
                        "The optimizer step or learning rate failed to restore.")
    validate_parameter_coverage(restored, FIXTURE_PARAMETERS)
    _compare(first, _local_snapshot(restored, restored_optimizer), device, rtol=0.0, atol=0.0)
    restored_loss = update(restored, restored_optimizer, 2)
    actual = _local_snapshot(restored, restored_optimizer)
    actual["fixture/loss"] = restored_loss
    # GPU kernels may accumulate floating-point sums in a different order.
    rtol, atol = (1e-4, 1e-6) if use_bf16 else (0.0, 0.0)
    delta = _compare(expected, actual, device, rtol=rtol, atol=atol)
    report = {**settings, "status": "passed", "fixture_parameters": FIXTURE_PARAMETERS, "ranks": 2,
              "backend": str(dist.get_backend()), "restored_step": 1, "compared_step": 2,
              "maximum_absolute_difference": delta, "comparison_rtol": rtol, "comparison_atol": atol,
              "checkpoint": str(checkpoint)}
    published = True
    if rank == 0:
        try:
            with (directory / "result.json").open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(report, indent=2) + "\n")
        except OSError:
            published = False
    _require_every_rank(published, device, "Could not publish the cluster probe result.")
    return report


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-dir", type=Path, required=True, help="Private, shared directory for fixture artifacts")
    args = cli.parse_args()
    if not torch.cuda.is_available() or not dist.is_nccl_available():
        cli.error("This cluster probe requires CUDA and NCCL on two allocated GPUs.")
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    if int(os.environ.get("WORLD_SIZE", "0")) != 2 or not 0 <= local_rank < torch.cuda.device_count():
        cli.error("Launch with torchrun using exactly two ranks and one process per GPU.")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=10))
    try:
        report = run_probe(args.output_dir, device)
        if dist.get_rank() == 0:
            print(json.dumps(report, indent=2))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
