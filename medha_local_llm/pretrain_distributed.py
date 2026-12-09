"""Pretrain native Medha with PyTorch FSDP2 and distributed checkpoints."""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import TypeVar, cast

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from medha_local_llm.model import MedhaTransformer, ModelConfig, RMSNorm
from medha_local_llm.pretrain_1b import batch, learning_rate, load_dataset, parser
from medha_local_llm.research_1b import research_config
from medha_local_llm.research_1t import trillion_config, verify_size

T = TypeVar("T")
CHECKPOINT_FORMAT = "medha-fsdp2-v1"


def checked_on_all_ranks(operation: Callable[[], T]) -> T:
    """Keep a rank-local data or filesystem error from stranding its peers."""
    result = None
    error = None
    try:
        result = operation()
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        error = f"rank {dist.get_rank()}: {exc}"
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    failures = [message for message in errors if message is not None]
    if failures:
        raise RuntimeError("\n".join(failures))
    return cast(T, result)


def build_model(config: ModelConfig, device: torch.device, seed: int, bf16: bool) -> MedhaTransformer:
    with torch.device("meta"):
        model = MedhaTransformer(config)
    mesh = init_device_mesh(device.type, (dist.get_world_size(),))
    precision = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16 if bf16 else None, reduce_dtype=torch.float32,
    )
    for block in model.blocks:
        fully_shard(block, mesh=mesh, mp_policy=precision, reshard_after_forward=True)
    fully_shard(model, mesh=mesh, mp_policy=precision)
    # The conversion must preserve the DTensor objects registered by FSDP and
    # the identity shared by the embedding and language-model head.
    previous = torch.__future__.get_swap_module_params_on_conversion()
    torch.__future__.set_swap_module_params_on_conversion(True)
    try:
        model.to_empty(device=device)
    finally:
        torch.__future__.set_swap_module_params_on_conversion(previous)
    if config.tie_embeddings and model.token_embedding.weight is not model.lm_head.weight:
        raise RuntimeError("Materialization broke the Medha embedding tie.")
    generator = torch.Generator(device=device).manual_seed(seed + dist.get_rank())
    residual_std = 0.02 / math.sqrt(2 * config.n_layers)
    norm_weights = {id(module.weight) for module in model.modules() if isinstance(module, RMSNorm)}
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            local = parameter.to_local()
            if id(parameter) in norm_weights:
                local.fill_(1.0)
            else:
                residual = name.endswith(("attention.out_proj.weight", "feed_forward.down_proj.weight"))
                local.normal_(0.0, residual_std if residual else 0.02, generator=generator)
    return model


def start_seed(base: int, step: int, rank: int, world: int) -> int:
    # Counter-based seed selection makes data position a function of the
    # persisted optimizer step and fixed world size. Validation uses its own RNG.
    return (base + step * world + rank) % (2**63)


def checkpoint_step(
    root: Path, step: int, settings: dict, model: MedhaTransformer, optimizer: torch.optim.Optimizer,
) -> None:
    final = root / f"step-{step:012d}"
    def open_stage() -> str | None:
        if dist.get_rank() == 0:
            if final.exists():
                raise FileExistsError(final)
            return tempfile.mkdtemp(prefix=f".step-{step:012d}.partial-", dir=root)
        return None

    paths = [checked_on_all_ranks(open_stage)]
    dist.broadcast_object_list(paths, src=0)
    stage = Path(paths[0])
    model_state, optimizer_state = get_state_dict(model, optimizer)
    dcp.save({"model": model_state, "optimizer": optimizer_state}, checkpoint_id=stage)

    def publish() -> None:
        if dist.get_rank() == 0:
            (stage / "run.json").write_text(json.dumps(settings | {"step": step}) + "\n", encoding="utf-8")
            # Publish only the complete checkpoint. A failed save leaves its
            # partial directory and every previously published step intact.
            stage.rename(final)

    checked_on_all_ranks(publish)


def load_progress(
    path: Path, settings: dict, model: MedhaTransformer, optimizer: torch.optim.Optimizer,
    target: int,
) -> int:
    def read_step() -> int:
        if path.name.startswith("."):
            raise ValueError("Resume requires a published checkpoint directory.")
        saved = json.loads((path / "run.json").read_text(encoding="utf-8"))
        step = saved.pop("step")
        if saved != settings or type(step) is not int or not 1 <= step < target:
            raise ValueError("Checkpoint settings must match and its step must precede the target.")
        return step

    step = checked_on_all_ranks(read_step)
    model_state, optimizer_state = get_state_dict(model, optimizer)
    state = {"model": model_state, "optimizer": optimizer_state}
    dcp.load(state, checkpoint_id=path)
    set_state_dict(model, optimizer, model_state_dict=state["model"], optim_state_dict=state["optimizer"])
    return step


def run(args: argparse.Namespace, device: torch.device, local_rank: int) -> None:
    rank, world = dist.get_rank(), dist.get_world_size()
    tokenizer, datasets, fingerprint = checked_on_all_ranks(
        lambda: load_dataset(args.data, args.sequence, verify_token_files=local_rank == 0)
    )
    fingerprints = [None] * world
    dist.all_gather_object(fingerprints, fingerprint)
    if len(set(fingerprints)) != 1:
        raise ValueError("Ranks must use the same corpus manifest.")
    if args.preset == "tiny":
        config = ModelConfig(vocab_size=tokenizer.vocab_size, block_size=args.sequence, n_embed=32,
                             n_heads=4, n_kv_heads=2, n_layers=2, dropout=0.0)
    else:
        config = trillion_config() if args.preset == "research-1t" else research_config()
    if args.sequence > config.block_size or config.vocab_size != tokenizer.vocab_size:
        raise ValueError("Training context or vocabulary does not match the selected preset.")
    if args.preset == "research-1t":
        size = verify_size()
        # FP32 weights, gradients and AdamW moments. This excludes activations
        # and the much larger unsharded layer working set.
        state_floor = 16 * size.unique_parameters // world
        free_bytes = checked_on_all_ranks(lambda: torch.cuda.mem_get_info(device)[0])
        fits = int(free_bytes >= state_floor)
        capacity = torch.tensor(fits, device=device)
        dist.all_reduce(capacity, op=dist.ReduceOp.MIN)
        if not capacity.item():
            raise ValueError("A rank has insufficient free GPU memory even for its ideal AdamW state shard.")

    def prepare_output() -> None:
        if rank == 0:
            args.checkpoint.mkdir(parents=True, exist_ok=args.resume is not None)

    checked_on_all_ranks(prepare_output)
    model = build_model(config, device, args.seed, args.bf16)
    model.gradient_checkpointing = not args.no_activation_checkpointing
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, foreach=False)
    settings = {
        "format": CHECKPOINT_FORMAT, "config": asdict(config), "dataset": fingerprint,
        "world_size": world, "device_type": device.type, "torch_version": str(torch.__version__),
        **{key: getattr(args, key) for key in (
            "preset", "sequence", "micro_batch", "accumulate", "seed", "lr", "warmup",
            "schedule_steps", "bf16", "no_activation_checkpointing",
        )},
    }
    step = load_progress(args.resume, settings, model, optimizer, args.steps) if args.resume else 0
    if rank == 0:
        print(json.dumps({
            "parameters": sum(param.numel() for param in model.parameters()), "world_size": world,
            "starting_step": step, "dataset": fingerprint,
        }), flush=True)

    def validation() -> float:
        model.eval()
        rng = torch.Generator().manual_seed(start_seed(args.seed + 2**62, 0, rank, world))
        losses = torch.zeros((), device=device)
        with torch.no_grad():
            for _ in range(args.eval_batches):
                x, y = batch(datasets["validation"], args.sequence, args.micro_batch, rng, device)
                _, loss = model(x, y)
                losses += loss.float()
        dist.all_reduce(losses)
        model.train()
        return losses.item() / (world * args.eval_batches)

    tokens_per_step = world * args.accumulate * args.micro_batch * args.sequence
    started = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    for current in range(step + 1, args.steps + 1):
        seed = start_seed(args.seed, current, rank, world)
        rng = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        rate = learning_rate(current, args.lr, args.warmup, args.schedule_steps)
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.accumulate):
            x, y = batch(datasets["train"], args.sequence, args.micro_batch, rng, device)
            _, loss = model(x, y)
            # Reduce each micro-batch to avoid retaining full gradients between passes.
            (loss / args.accumulate).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False, error_if_nonfinite=True)
        optimizer.step()
        if current % args.save_every == 0 or current == args.steps:
            validation_loss = validation()
            if not math.isfinite(validation_loss):
                raise ValueError("Validation loss is not finite.")
            checkpoint_step(args.checkpoint, current, settings, model, optimizer)
            peak = {}
            if device.type == "cuda":
                memory = torch.tensor(torch.cuda.max_memory_allocated(device), device=device)
                dist.all_reduce(memory, op=dist.ReduceOp.MAX)
                peak["max_rank_cuda_allocated_bytes"] = memory.item()
            if rank == 0:
                print(json.dumps({
                    "step": current, "tokens_seen": current * tokens_per_step, "lr": rate,
                    "validation_loss": validation_loss, "gradient_norm": norm.item(),
                    "tokens_per_second": (current - step) * tokens_per_step / (time.monotonic() - started),
                    **peak,
                }), flush=True)


def main() -> None:
    cli = parser(distributed=True)
    cli.description = __doc__
    args = cli.parse_args()
    if args.device not in {"cpu", "cuda"}:
        cli.error("Use --device cpu or cuda. torchrun assigns each rank its local device.")
    if min(args.steps, args.sequence, args.micro_batch, args.accumulate, args.save_every, args.eval_batches) < 1:
        cli.error("Steps, sequence, batches, accumulation, and save interval must be positive.")
    if not 0 <= args.warmup < args.schedule_steps or args.steps > args.schedule_steps:
        cli.error("Expected 0 <= warmup < schedule-steps and steps <= schedule-steps.")
    if not math.isfinite(args.lr) or args.lr <= 0 or not 0 <= args.seed < 2**62:
        cli.error("Use a finite positive learning rate and a seed in [0, 2**62).")
    if any(key not in os.environ for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE")):
        cli.error("Launch with torchrun.")
    if args.preset == "research-1t" and (args.device != "cuda" or not args.bf16):
        cli.error("The 1T preset requires CUDA and --bf16.")
    if args.device == "cpu" and (args.preset != "tiny" or args.bf16):
        cli.error("The CPU proof of concept supports only the tiny FP32 preset.")
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cpu")
    if args.device == "cuda":
        if not torch.cuda.is_available() or local_rank >= torch.cuda.device_count():
            cli.error("The assigned CUDA device is unavailable.")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        if args.bf16 and not torch.cuda.is_bf16_supported():
            cli.error("The assigned CUDA device does not support BF16.")
    if device.type == "cuda":
        dist.init_process_group("nccl", device_id=device)
    else:
        dist.init_process_group("gloo")
    try:
        run(args, device, local_rank)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
