"""Train the full dense Medha model on an allocated cluster using FSDP2."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import time
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import torch
from torch import distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor

from medha_local_llm.model import MedhaTransformer, ModelConfig
from medha_local_llm.pretrain_1b import learning_rate
from medha_local_llm.research_1t import trillion_config


EXPECTED_PARAMETERS = 1_001_103_584_256


def verify_graph(config: ModelConfig, sequence: int) -> dict:
    """Trace the real loss through every unique weight without allocating its data."""
    if not 1 <= sequence <= config.block_size:
        raise ValueError("The sequence must fit the configured model context.")
    with torch.device("meta"):
        model = MedhaTransformer(config)
        tokens = torch.empty((1, sequence), dtype=torch.long)
        _, loss = model(tokens, tokens)
        loss.backward()
    parameters = list(model.parameters())
    if any(not p.requires_grad or p.grad is None or p.grad.shape != p.shape for p in parameters):
        raise RuntimeError("One or more trainable tensors are disconnected from the language-model loss.")
    if model.token_embedding.weight is not model.lm_head.weight:
        raise RuntimeError("The input and output embeddings must share their weight.")
    return {"verification": "metadata_only_backward", "sequence": sequence,
            "unique_tensors_with_gradient": len(parameters),
            "unique_parameters_in_gradient_shapes": sum(p.numel() for p in parameters),
            "numeric_optimizer_steps": 0}


def check_options(args: argparse.Namespace) -> None:
    positive = (args.steps, args.schedule_steps, args.micro_batch, args.accumulate,
                args.save_every, args.eval_batches, args.timeout_minutes)
    if min(positive) < 1 or not 0 <= args.warmup < args.schedule_steps or args.steps > args.schedule_steps:
        raise ValueError("Check the positive step/batch limits and the warmup and schedule horizons.")
    if not 0 < args.sequence <= trillion_config().block_size or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Use a supported sequence length and a finite positive learning rate.")
    if not 0 <= args.seed < 2**63:
        raise ValueError("Seed must be a nonnegative signed 64-bit integer.")


def check_capacity(world: int, free_gpu_bytes: int, free_checkpoint_bytes: int) -> None:
    if world < 2:
        raise ValueError("Launch with torchrun on an allocated multi-GPU cluster.")
    # These are necessary floors; all-gathers, activations and filesystem overhead
    # also need headroom. Passing this check cannot predict the measured peak.
    local_state_floor = (16 * EXPECTED_PARAMETERS + world - 1) // world
    if free_gpu_bytes <= local_state_floor:
        raise ValueError(f"Insufficient free GPU memory. The ideal state floor is {local_state_floor} bytes per rank.")
    if free_checkpoint_bytes < 12 * EXPECTED_PARAMETERS:
        raise ValueError("Shared storage cannot fit one FP32 model and its two AdamW moments.")


def clip_sharded_gradients(model: MedhaTransformer, device: torch.device, world: int) -> None:
    """Compute one global L2 norm from disjoint FP32 shards; keep gradients local."""
    squares = torch.zeros((), device=device, dtype=torch.float64)
    grads = []
    params = list(model.parameters())
    for parameter in params:
        if (parameter.grad is None or not isinstance(parameter.grad, DTensor)
                or parameter.grad.placements != parameter.placements):
            continue
        grad = parameter.grad.to_local()
        grads.append(grad)
        squares += torch.linalg.vector_norm(grad.detach(), dtype=torch.float64).square()
    totals = torch.stack((squares, squares.new_tensor(len(grads))))
    dist.all_reduce(totals)
    if int(totals[1].item()) != len(params) * world:
        raise RuntimeError("A trainable parameter did not receive its expected gradient shard on every rank.")
    norm = totals[0].sqrt()
    if not torch.isfinite(norm).item():
        raise ValueError("Non-finite gradient norm. The optimizer step was skipped.")
    factor = (1.0 / (norm + 1e-6)).clamp(max=1.0).float()
    for grad in grads:
        grad.mul_(factor)


def cluster_storage(args: argparse.Namespace, device: torch.device) -> int:
    size = 0
    if dist.get_rank() == 0:
        try:
            args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            size = shutil.disk_usage(args.checkpoint_dir).free
        except OSError:
            size = -1
    result = torch.tensor(size, dtype=torch.int64, device=device)
    dist.broadcast(result, src=0)
    if result.item() < 0:
        raise ValueError("Rank zero cannot access the shared checkpoint directory.")
    return int(result.item())


def check_checkpoint_plan(args: argparse.Namespace, device: torch.device) -> int:
    """Reject existing future outputs before a full-size model or optimizer is allocated."""
    completed = 0
    error = b""
    rank = dist.get_rank()
    if rank == 0:
        try:
            if args.resume is not None:
                marker = args.resume / "complete.json"
                manifest = json.loads(marker.read_bytes())
                if (not isinstance(manifest, dict) or type(manifest.get("step")) is not int
                        or not 1 <= manifest["step"] < 2**63):
                    raise ValueError(f"Invalid completed step in {marker}.")
                completed = manifest["step"]
            if completed >= args.steps:
                raise ValueError("The absolute step target must exceed the checkpoint's completed step.")
            # One directory scan avoids a shared-filesystem stat for every planned save.
            # Directory entries include files and dangling symlinks that would also block publication.
            for entry in args.checkpoint_dir.iterdir():
                match = re.fullmatch(r"step-([0-9]{8,})", entry.name)
                if match is None:
                    continue
                step = int(match[1])
                if entry.name != f"step-{step:08d}" or not completed < step <= args.steps:
                    continue
                if step == args.steps or step % args.save_every == 0:
                    raise ValueError(f"Checkpoint destination {entry} already exists. Choose a fresh output "
                                     "directory or resume from a suitable completed checkpoint.")
        except (OSError, ValueError) as exc:
            error = f"Checkpoint plan failed: {exc}".encode("utf-8", errors="replace")[:4096]
            completed = 0

    # Numeric collectives also work on installations without NumPy. Every rank must
    # see a coordinator error before peers can enter data verification or FSDP collectives.
    header = torch.tensor([completed, len(error)], device=device, dtype=torch.int64)
    dist.broadcast(header, src=0)
    completed, error_size = header.tolist()
    if error_size:
        payload = (torch.tensor(list(error), device=device, dtype=torch.uint8) if rank == 0
                   else torch.empty(error_size, device=device, dtype=torch.uint8))
        dist.broadcast(payload, src=0)
        raise ValueError(bytes(payload.tolist()).decode("utf-8", errors="replace"))
    return completed


def run(args: argparse.Namespace, device: torch.device) -> None:
    from medha_local_llm.sharded_checkpoint import load_checkpoint, save_checkpoint
    from medha_local_llm.sharded_data import load_sharded_dataset, sample_batch
    from medha_local_llm.sharded_model import build_sharded_model, validate_parameter_coverage
    from medha_local_llm.sharded_storage import verify_shared_directory

    rank, world = dist.get_rank(), dist.get_world_size()
    # Fail collectively if ranks disagree on the run. Different loop lengths can
    # otherwise leave a subset waiting forever in gradient or checkpoint collectives.
    launch = json.dumps(vars(args), sort_keys=True, default=str).encode()
    local_hash = torch.tensor(list(hashlib.sha256(launch).digest()), dtype=torch.uint8, device=device)
    root_hash = local_hash.clone()
    dist.broadcast(root_hash, src=0)
    agree = (local_hash == root_hash).all().to(torch.int32)
    dist.all_reduce(agree, op=dist.ReduceOp.MIN)
    if not agree.item():
        raise ValueError("Ranks received different training arguments.")
    supports_bf16 = torch.tensor(int(torch.cuda.is_bf16_supported(including_emulation=False)), device=device)
    dist.all_reduce(supports_bf16, op=dist.ReduceOp.MIN)
    if not supports_bf16.item():
        raise ValueError("This trainer requires native BF16 support on every participating GPU.")
    free = torch.tensor(torch.cuda.mem_get_info(device)[0], dtype=torch.int64, device=device)
    dist.all_reduce(free, op=dist.ReduceOp.MIN)
    check_capacity(world, int(free.item()), cluster_storage(args, device))
    verify_shared_directory(args.checkpoint_dir, device)
    planned_start = check_checkpoint_plan(args, device)

    config = trillion_config()
    _, data, fingerprint = load_sharded_dataset(args.data, args.sequence, expected_vocab_size=config.vocab_size)
    settings = {"algorithm": "medha-dense-fsdp2-adamw-v1", "config": asdict(config),
                "corpus_sha256": fingerprint, "world_size": world, "torch_version": str(torch.__version__),
                "sequence": args.sequence, "micro_batch": args.micro_batch, "accumulate": args.accumulate,
                "seed": args.seed, "lr": args.lr, "warmup": args.warmup, "schedule_steps": args.schedule_steps}
    mesh = init_device_mesh("cuda", (world,))
    model = build_sharded_model(config, mesh, seed=args.seed)
    model.gradient_checkpointing = True
    validate_parameter_coverage(model, EXPECTED_PARAMETERS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, foreach=False)
    step = load_checkpoint(args.resume, model, optimizer, settings=settings) if args.resume else 0
    if step != planned_start:
        raise ValueError("The completed checkpoint step changed after the destination check.")

    def loss_for(split: str, current: int, microbatch: int) -> torch.Tensor:
        x, y = sample_batch(data[split], split=split, step=current, microbatch=microbatch, rank=rank,
                            seed=args.seed, device=device, size=args.micro_batch, sequence=args.sequence)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(x, y)[1]

    tokens_per_step = world * args.accumulate * args.micro_batch * args.sequence
    if rank == 0:
        print(json.dumps({"world_size": world, "unique_parameters": EXPECTED_PARAMETERS,
                          "starting_step": step, "tokens_per_step": tokens_per_step}), flush=True)
    model.train()
    torch.cuda.synchronize(device)
    window_start = time.perf_counter()
    window_step = step
    for current in range(step + 1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(current, args.lr, args.warmup, args.schedule_steps)
        for microbatch in range(args.accumulate):
            # Reduce-scatter each backward so that accumulation never retains full gradients.
            (loss_for("train", current, microbatch) / args.accumulate).backward()
        clip_sharded_gradients(model, device, world)
        optimizer.step()
        if current % args.save_every and current != args.steps:
            continue
        torch.cuda.synchronize(device)
        train_seconds = time.perf_counter() - window_start
        model.eval()
        with torch.no_grad():
            heldout = torch.zeros((), device=device, dtype=torch.float64)
            for index in range(args.eval_batches):
                heldout += loss_for("validation", current, index).double()
            dist.all_reduce(heldout)
            # All ranks and batches contribute exactly sequence * micro_batch targets.
            validation_loss = heldout.item() / (world * args.eval_batches)
        if not math.isfinite(validation_loss):
            raise ValueError("Validation loss is non-finite. Previous checkpoints were preserved.")
        destination = args.checkpoint_dir / f"step-{current:08d}"
        if cluster_storage(args, device) < 12 * EXPECTED_PARAMETERS:
            raise ValueError("Insufficient shared space for the next checkpoint; earlier checkpoints were retained.")
        save_started = time.perf_counter()
        save_checkpoint(destination, model, optimizer, step=current, settings=settings)
        # Take the slowest worker's elapsed time. Rank zero may have faster I/O
        # or more free memory than the process that limits the job's throughput.
        metrics = torch.tensor([train_seconds, time.perf_counter() - save_started,
                                torch.cuda.max_memory_allocated(device)], device=device, dtype=torch.float64)
        dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
        if rank == 0:
            elapsed, save_seconds, peak_memory = metrics.tolist()
            print(json.dumps({"step": current, "tokens_seen": tokens_per_step * current,
                              "validation_loss_nats": validation_loss, "checkpoint": str(destination),
                              "train_tokens_per_second": tokens_per_step * (current - window_step) / elapsed,
                              "train_seconds": elapsed, "checkpoint_seconds": save_seconds,
                              "peak_pytorch_allocated_gpu_bytes": int(peak_memory)}), flush=True)
        model.train()
        window_start = time.perf_counter()
        window_step = current


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    graph = modes.add_parser("verify-graph", help="Check full-shape gradient coverage on metadata tensors")
    graph.add_argument("--sequence", type=int, default=4096)
    training = modes.add_parser("train", help="Take real optimizer steps under torchrun on allocated GPUs")
    training.add_argument("--data", required=True, type=Path)
    training.add_argument("--checkpoint-dir", required=True, type=Path)
    training.add_argument("--resume", type=Path, help="Trusted, completed checkpoint directory on shared storage")
    training.add_argument("--steps", required=True, type=int, help="Absolute target optimizer step")
    training.add_argument("--schedule-steps", required=True, type=int)
    training.add_argument("--sequence", type=int, default=4096)
    training.add_argument("--micro-batch", type=int, default=1)
    training.add_argument("--accumulate", type=int, default=1)
    training.add_argument("--lr", type=float, default=1e-4)
    training.add_argument("--warmup", type=int, default=0)
    training.add_argument("--save-every", type=int, default=100)
    training.add_argument("--eval-batches", type=int, default=4)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--timeout-minutes", type=int, default=120)
    return cli


def main() -> None:
    cli = parser()
    args = cli.parse_args()
    try:
        if args.mode == "verify-graph":
            report = verify_graph(trillion_config(), args.sequence)
            if report["unique_parameters_in_gradient_shapes"] != EXPECTED_PARAMETERS:
                raise ValueError("The dense architecture differs from the full-parameter target.")
            print(json.dumps(report, indent=2))
            return
        check_options(args)
        if not torch.cuda.is_available() or not dist.is_nccl_available():
            raise ValueError("Real 1T training requires a CUDA-enabled PyTorch build and an allocated NCCL GPU cluster.")
        rank = int(os.getenv("LOCAL_RANK", "-1"))
        if int(os.getenv("WORLD_SIZE", "1")) < 2 or not 0 <= rank < torch.cuda.device_count():
            raise ValueError("Use torchrun with one process per allocated GPU.")
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=args.timeout_minutes))
        try:
            run(args, device)
        finally:
            dist.destroy_process_group()
    except ValueError as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
