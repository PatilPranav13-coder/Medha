"""Randomly initialize and pretrain Medha on locally prepared token streams."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch

from medha_local_llm.model import CHECKPOINT_VERSION, MedhaTransformer, ModelConfig, save_checkpoint
from medha_local_llm.research_1b import research_config
from medha_local_llm.tokenizer import ByteBPETokenizer

TRAINING_VERSION = 1


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_dataset(root: Path, sequence: int) -> tuple[ByteBPETokenizer, dict[str, torch.Tensor], str]:
    if sys.byteorder != "little":
        raise ValueError("The memory-mapped pretrainer currently requires a little-endian host.")
    metadata = (root / "manifest.json").read_bytes()
    manifest = json.loads(metadata)
    if manifest.get("format") != "medha-token-stream-i16le-v1":
        raise ValueError("Expected a prepared Medha pretraining corpus.")
    tokenizer_path = root / "tokenizer.json"
    if _sha256(tokenizer_path) != manifest["tokenizer_sha256"]:
        raise ValueError("Tokenizer digest differs from manifest.")
    tokenizer = ByteBPETokenizer.from_state(json.loads(tokenizer_path.read_bytes()))
    if tokenizer.vocab_size != manifest["vocab_size"]:
        raise ValueError("Tokenizer vocabulary differs from manifest.")
    tokens = {}
    for split in ("train", "validation"):
        spec = manifest["splits"][split]
        path = root / (split + ".bin")
        count = spec["tokens"]
        if type(count) is not int or count <= sequence or path.stat().st_size != 2 * count:
            raise ValueError(f"{split} size is invalid or too short for the requested context.")
        if _sha256(path) != spec["sha256"]:
            raise ValueError(f"{split} token digest differs from manifest.")
        tokens[split] = torch.from_file(str(path), size=count, dtype=torch.int16)
    return tokenizer, tokens, hashlib.sha256(metadata).hexdigest()


def batch(data: torch.Tensor, sequence: int, size: int, rng: torch.Generator,
          device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(data.numel() - sequence, (size,), generator=rng)
    window = starts[:, None] + torch.arange(sequence + 1)
    tokens = data[window].to(device=device, dtype=torch.long)
    return tokens[:, :-1], tokens[:, 1:]


def learning_rate(step: int, peak: float, warmup: int, horizon: int) -> float:
    if step <= warmup:
        return peak * step / max(1, warmup)
    progress = min(1.0, (step - warmup) / (horizon - warmup))
    return peak * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _device_snapshot(device: torch.device) -> dict:
    snapshot = {"device": str(device), "device_type": device.type}
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        snapshot.update({
            "name": properties.name,
            "compute_capability": [properties.major, properties.minor],
            "free_memory_bytes": int(free_bytes),
            "total_memory_bytes": int(total_bytes),
            "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        })
    return snapshot


def _cuda_memory_snapshot(device: torch.device) -> dict | None:
    if device.type != "cuda":
        return None
    torch.cuda.synchronize(device)
    return {
        "current_allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "current_reserved_bytes": int(torch.cuda.memory_reserved(device)),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }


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
    metrics_path = args.metrics_out
    if metrics_path is not None:
        metrics_path = Path(metrics_path)
        reserved_paths = [args.checkpoint, args.resume, args.export]
        if metrics_path.exists() or metrics_path.is_symlink():
            raise ValueError("Metrics output must be a new file; existing telemetry is never overwritten.")
        if any(path is not None and metrics_path.resolve() == Path(path).resolve() for path in reserved_paths):
            raise ValueError("Metrics output must be distinct from checkpoints and model exports.")
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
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
        "dataset_fingerprint": corpus_id, "sequence": args.sequence, "micro_batch": args.micro_batch,
        "accumulate": args.accumulate, "lr": args.lr, "warmup": args.warmup,
        "schedule_steps": args.schedule_steps, "bf16": args.bf16, "device_type": device.type,
        "activation_checkpointing": model.gradient_checkpointing, "seed": args.seed,
    }
    step = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True, mmap=True)
        progress = state.get("training", {})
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

    def validate() -> float:
        valid_rng = torch.Generator().manual_seed(args.seed + 2)
        model.eval()
        losses = []
        with torch.no_grad(), amp():
            for _ in range(args.eval_batches):
                x, y = batch(datasets["validation"], args.sequence, args.micro_batch, valid_rng, device)
                _, loss = model(x, y)
                losses.append(float(loss))
        model.train()
        return sum(losses) / len(losses)

    metrics_stream = metrics_path.open("x", encoding="utf-8") if metrics_path is not None else None

    def emit_metrics(event: dict) -> None:
        if metrics_stream is None:
            return
        metrics_stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        metrics_stream.flush()

    parameter_count = sum(p.numel() for p in model.parameters())
    tokens_per_step = args.sequence * args.micro_batch * args.accumulate
    run_started = time.perf_counter()
    run_train_seconds = 0.0
    last_completed_step = step
    last_checkpoint_step = step
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    run_metadata = {
        "event": "run_started",
        "timestamp_utc": _utc_now(),
        "trainer_version": TRAINING_VERSION,
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "preset": args.preset,
        "parameter_count": parameter_count,
        "model_config": asdict(config),
        "dataset_fingerprint": corpus_id,
        "tokenizer_sha256": _sha256(args.data / "tokenizer.json"),
        "train_tokens": int(datasets["train"].numel()),
        "validation_tokens": int(datasets["validation"].numel()),
        "train_sha256": json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))["splits"]["train"]["sha256"],
        "validation_sha256": json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))["splits"]["validation"]["sha256"],
        "settings": settings,
        "starting_step": step,
        "target_step": args.steps,
        "device": _device_snapshot(device),
        "metrics_scope": "This invocation only; resumed prior wall-clock timings are not inferred.",
    }
    emit_metrics(run_metadata)
    print(json.dumps({"parameters": parameter_count, "preset": args.preset,
                      "device": str(device), "train_tokens": datasets["train"].numel(),
                      "validation_tokens": datasets["validation"].numel(), "starting_step": step}), flush=True)
    history = []
    model.train()
    try:
        for current in range(step + 1, args.steps + 1):
            step_started = time.perf_counter()
            batch_prepare_seconds = 0.0
            optimizer.zero_grad(set_to_none=True)
            rate = learning_rate(current, args.lr, args.warmup, args.schedule_steps)
            for group in optimizer.param_groups:
                group["lr"] = rate
            mean_loss = None
            for _ in range(args.accumulate):
                batch_started = time.perf_counter()
                x, y = batch(datasets["train"], args.sequence, args.micro_batch, train_rng, device)
                batch_prepare_seconds += time.perf_counter() - batch_started
                with amp():
                    _, loss = model(x, y)
                detached_loss = loss.detach()
                mean_loss = detached_loss if mean_loss is None else mean_loss + detached_loss
                (loss / args.accumulate).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            step_seconds = max(time.perf_counter() - step_started, 1e-9)
            run_train_seconds += step_seconds
            train_loss = float(mean_loss / args.accumulate)
            last_completed_step = current

            if current % args.save_every == 0 or current == args.steps:
                validation_started = time.perf_counter()
                validation_loss = validate()
                validation_seconds = time.perf_counter() - validation_started
                if not math.isfinite(validation_loss):
                    raise ValueError("Validation loss is not finite; the last good checkpoint was not replaced.")

                checkpoint_started = time.perf_counter()
                save_checkpoint(args.checkpoint, model, tokenizer, training_state={
                    "version": TRAINING_VERSION, "step": current, "settings": settings,
                    "optimizer": optimizer.state_dict(), "sampling_rng": train_rng.get_state(),
                    "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device)
                    if device.type == "cuda" else None,
                })
                checkpoint_seconds = time.perf_counter() - checkpoint_started
                checkpoint_bytes = args.checkpoint.stat().st_size
                last_checkpoint_step = current
                run_tokens_seen = (current - step) * tokens_per_step
                row = {
                    "step": current,
                    "tokens_seen": current * tokens_per_step,
                    "run_tokens_seen": run_tokens_seen,
                    "train_loss": train_loss,
                    "lr": rate,
                    "validation_loss": validation_loss,
                    "step_seconds": step_seconds,
                    "tokens_per_second": tokens_per_step / step_seconds,
                    "run_average_tokens_per_second": run_tokens_seen / max(run_train_seconds, 1e-9),
                    "batch_prepare_seconds": batch_prepare_seconds,
                    "validation_seconds": validation_seconds,
                    "checkpoint_seconds": checkpoint_seconds,
                    "checkpoint_bytes": checkpoint_bytes,
                }
                cuda_memory = _cuda_memory_snapshot(device)
                if cuda_memory is not None:
                    row["cuda_memory"] = cuda_memory
                row["event"] = "checkpoint_metrics"
                row["timestamp_utc"] = _utc_now()
                row["checkpoint_name"] = args.checkpoint.name
                print(json.dumps({key: value for key, value in row.items()
                                   if key not in {"event", "timestamp_utc", "cuda_memory", "checkpoint_name"}}
                                  | ({"cuda_memory": cuda_memory} if cuda_memory is not None else {}), allow_nan=False),
                      flush=True)
                history.append(row)
                emit_metrics(row)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)

        export_seconds = None
        export_bytes = None
        if args.export is not None:
            export_started = time.perf_counter()
            save_checkpoint(args.export, model, tokenizer)
            export_seconds = time.perf_counter() - export_started
            export_bytes = args.export.stat().st_size
        completed = {
            "event": "run_completed",
            "timestamp_utc": _utc_now(),
            "last_completed_step": last_completed_step,
            "last_checkpoint_step": last_checkpoint_step,
            "steps_completed_this_invocation": last_completed_step - step,
            "run_tokens_seen": (last_completed_step - step) * tokens_per_step,
            "training_seconds_this_invocation": run_train_seconds,
            "run_average_tokens_per_second": (
                (last_completed_step - step) * tokens_per_step / max(run_train_seconds, 1e-9)
            ),
            "checkpoint_name": args.checkpoint.name,
            "checkpoint_bytes": args.checkpoint.stat().st_size,
            "export_name": args.export.name if args.export is not None else None,
            "export_seconds": export_seconds,
            "export_bytes": export_bytes,
            "elapsed_seconds_including_validation_and_saves": time.perf_counter() - run_started,
        }
        emit_metrics(completed)
        return history
    except BaseException as exc:
        emit_metrics({
            "event": "run_failed",
            "timestamp_utc": _utc_now(),
            "last_completed_step": last_completed_step,
            "last_checkpoint_step": last_checkpoint_step,
            "error_type": type(exc).__name__,
        })
        raise
    finally:
        if metrics_stream is not None:
            metrics_stream.close()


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
    out.add_argument("--metrics-out", type=Path, help="New JSONL telemetry file; existing files are never overwritten")
    return out


if __name__ == "__main__":
    train(parser().parse_args())
