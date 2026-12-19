"""Randomly initialize and pretrain Medha on locally prepared token streams."""
from __future__ import annotations

import argparse
import json
import math
import sys
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch

from medha_local_llm.model import CHECKPOINT_VERSION, MedhaTransformer, ModelConfig, save_checkpoint
from medha_local_llm.research_1b import research_config
from medha_local_llm.token_stream import V2, validate_corpus
from medha_local_llm.tokenizer import ByteBPETokenizer

TRAINING_VERSION = 1


def load_dataset(
    root: Path, sequence: int, *, verify_token_files: bool = True,
) -> tuple[ByteBPETokenizer, dict[str, torch.Tensor], str]:
    if sys.byteorder != "little":
        raise ValueError("The memory-mapped pretrainer requires a little-endian host.")
    tokenizer, manifest, fingerprint = validate_corpus(
        root, sequence, verify_token_files=verify_token_files,
    )
    dtype = torch.int32 if manifest["format"] == V2 else torch.int16
    tokens = {
        split: torch.from_file(str(root / f"{split}.bin"), size=manifest["splits"][split]["tokens"], dtype=dtype)
        for split in ("train", "validation")
    }
    return tokenizer, tokens, fingerprint


def batch(data: torch.Tensor, sequence: int, size: int, rng: torch.Generator,
          device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(data.numel() - sequence, (size,), generator=rng)
    window = starts[:, None] + torch.arange(sequence + 1)
    tokens = data[window].to(device=device, dtype=torch.long)
    return tokens[:, :-1], tokens[:, 1:]


def packed_batch(
    data: torch.Tensor, sequence: int, size: int, rng: torch.Generator,
    device: torch.device, bos_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mark every new document, including the final next-token label.

    Windows can start mid-document. Only a trusted BOS in the prepared stream
    denotes a change, so literal role tokens in user text cannot reset attention.
    """
    x, y = batch(data, sequence, size, rng, device)
    if sequence == 1:
        # Every EOS -> BOS pair has zero valid targets. Resample those single
        # positions uniformly to avoid a step with an undefined mean loss.
        for _ in range(64):
            invalid = y.eq(bos_token_id)
            if not invalid.any():
                break
            a, b = batch(data, sequence, size, rng, device)
            x = torch.where(invalid, a, x)
            y = torch.where(invalid, b, y)
        else:
            raise ValueError("No scorable single-token sample found.")
    documents = torch.cat((x[:, :1], y), dim=1).eq(bos_token_id).cumsum(dim=1)
    return x, y, documents


def learning_rate(step: int, peak: float, warmup: int, horizon: int) -> float:
    if step <= warmup:
        return peak * step / max(1, warmup)
    progress = min(1.0, (step - warmup) / (horizon - warmup))
    return peak * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)


def train(args: argparse.Namespace) -> list[dict]:
    if min(args.steps, args.sequence, args.micro_batch, args.accumulate, args.save_every, args.eval_batches) < 1:
        raise ValueError("Steps, sequence, batches, accumulation, and save interval must be positive.")
    if not 0 <= args.warmup < args.schedule_steps or args.steps > args.schedule_steps:
        raise ValueError("Expected 0 <= warmup < schedule-steps and steps <= schedule-steps.")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Learning rate must be finite and positive.")
    if args.checkpoint.exists() and (args.resume is None or args.checkpoint.resolve() != args.resume.resolve()):
        raise ValueError("Refusing to replace an existing checkpoint without explicit in-place resume.")
    if args.export is not None and (
        args.export.exists() or args.export.resolve() == args.checkpoint.resolve()
    ):
        raise ValueError("Export must be a new path distinct from the training checkpoint.")
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Expected a CPU or CUDA device.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available. Use the tiny CPU preset to test the pipeline.")
    if args.preset == "research-1b" and device.type != "cuda":
        raise ValueError("The 1B trainer requires CUDA; use --preset tiny --device cpu for smoke tests.")
    if args.bf16 and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("--bf16 requires a CUDA device that supports bfloat16.")
    config_limit = research_config().block_size if args.preset == "research-1b" else 128
    if args.sequence > config_limit:
        raise ValueError(f"Sequence length exceeds preset limit of {config_limit}.")
    tokenizer, datasets, corpus_id = load_dataset(args.data, args.sequence)
    config = research_config() if args.preset == "research-1b" else ModelConfig(
        vocab_size=tokenizer.vocab_size, block_size=args.sequence,
        n_embed=32, n_heads=4, n_kv_heads=2, n_layers=2, dropout=0.0,
    )
    if config.vocab_size != tokenizer.vocab_size:
        raise ValueError("The 1B preset requires a 32,768-token Medha-trained tokenizer.")

    # Fresh runs initialize every weight here; resuming accepts only this trainer's native checkpoint.
    torch.manual_seed(args.seed)
    train_rng = torch.Generator().manual_seed(args.seed + 1)
    with torch.device(device):
        model = MedhaTransformer(config)
    # Scale residual output initializations with depth; resuming then reloads saved weights.
    residual_std = 0.02 / math.sqrt(2 * config.n_layers)
    for layer in model.blocks:
        torch.nn.init.normal_(layer.attention.out_proj.weight, std=residual_std)
        torch.nn.init.normal_(layer.feed_forward.down_proj.weight, std=residual_std)
    model.gradient_checkpointing = not args.no_activation_checkpointing
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=device.type == "cuda")
    settings = {
        "document_isolation": True,
        "dataset_fingerprint": corpus_id, "sequence": args.sequence, "micro_batch": args.micro_batch,
        "accumulate": args.accumulate, "lr": args.lr, "warmup": args.warmup,
        "schedule_steps": args.schedule_steps, "bf16": args.bf16, "device_type": device.type,
        "activation_checkpointing": model.gradient_checkpointing, "seed": args.seed,
    }
    step = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True, mmap=True)
        progress = state.get("training", {})
        # Old checkpoints used cross-document attention. Reproduce their
        # objective only on a matching legacy stream, never silently change it.
        if datasets["train"].dtype == torch.int16 and "document_isolation" not in progress.get("settings", {}):
            settings.pop("document_isolation")
        if (state.get("checkpoint_version") != CHECKPOINT_VERSION or state.get("config") != asdict(config)
                or state.get("tokenizer") != tokenizer.state() or progress.get("version") != TRAINING_VERSION
                or progress.get("settings") != settings):
            raise ValueError("Resume requires a matching native checkpoint, dataset and training settings.")
        step = progress["step"]
        if type(step) is not int or not 1 <= step < args.steps:
            raise ValueError("--steps is the absolute target and must exceed the saved step.")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(progress["optimizer"])
        train_rng.set_state(progress["sampling_rng"])
        torch.set_rng_state(progress["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(progress["cuda_rng"], device=device)
        del state, progress

    def amp():
        return torch.autocast("cuda", dtype=torch.bfloat16) if args.bf16 else nullcontext()

    def next_loss(split: str, rng: torch.Generator) -> torch.Tensor:
        inputs = (datasets[split], args.sequence, args.micro_batch, rng, device)
        if settings.get("document_isolation"):
            x, y, documents = packed_batch(*inputs, tokenizer.bos_token_id)
            _, loss = model(x, y, document_ids=documents)
        else:
            x, y = batch(*inputs)
            _, loss = model(x, y)
        return loss

    def validate() -> float:
        valid_rng = torch.Generator().manual_seed(args.seed + 2)
        model.eval()
        losses = []
        with torch.no_grad(), amp():
            for _ in range(args.eval_batches):
                losses.append(float(next_loss("validation", valid_rng)))
        model.train()
        return sum(losses) / len(losses)

    print(json.dumps({"parameters": sum(p.numel() for p in model.parameters()), "preset": args.preset,
                      "document_isolation": settings.get("document_isolation", False),
                      "device": str(device), "train_tokens": datasets["train"].numel(),
                      "validation_tokens": datasets["validation"].numel(), "starting_step": step}), flush=True)
    history = []
    model.train()
    for current in range(step + 1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        rate = learning_rate(current, args.lr, args.warmup, args.schedule_steps)
        for group in optimizer.param_groups:
            group["lr"] = rate
        for _ in range(args.accumulate):
            with amp():
                loss = next_loss("train", train_rng)
            (loss / args.accumulate).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if current % args.save_every == 0 or current == args.steps:
            validation_loss = validate()
            if not math.isfinite(validation_loss):
                raise ValueError("Validation loss is not finite; the last good checkpoint was not replaced.")
            row = {"step": current, "tokens_seen": current * args.sequence * args.micro_batch * args.accumulate,
                   "lr": rate, "validation_loss": validation_loss}
            print(json.dumps(row), flush=True)
            history.append(row)
            save_checkpoint(args.checkpoint, model, tokenizer, training_state={
                "version": TRAINING_VERSION, "step": current, "settings": settings,
                "optimizer": optimizer.state_dict(), "sampling_rng": train_rng.get_state(),
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device)
                if device.type == "cuda" else None,
            })
    if args.export is not None:
        save_checkpoint(args.export, model, tokenizer)
    return history


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--data", type=Path, required=True)
    out.add_argument("--checkpoint", type=Path, required=True)
    out.add_argument("--resume", type=Path)
    out.add_argument("--export", type=Path, help="Optional model-only checkpoint for evaluation")
    out.add_argument("--preset", choices=("research-1b", "tiny"), default="research-1b")
    out.add_argument("--device", default="cuda")
    out.add_argument("--bf16", action="store_true")
    out.add_argument("--no-activation-checkpointing", action="store_true")
    out.add_argument("--steps", type=int, required=True, help="Absolute optimizer step to stop at")
    out.add_argument("--sequence", type=int, default=512)
    out.add_argument("--micro-batch", type=int, default=1)
    out.add_argument("--accumulate", type=int, default=8)
    out.add_argument("--lr", type=float, default=3e-4)
    out.add_argument("--warmup", type=int, default=100)
    out.add_argument("--schedule-steps", type=int, default=100_000)
    out.add_argument("--save-every", type=int, default=1000)
    out.add_argument("--eval-batches", type=int, default=8)
    out.add_argument("--seed", type=int, default=42)
    return out


if __name__ == "__main__":
    train(parser().parse_args())
