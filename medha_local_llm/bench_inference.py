"""Repeatable local benchmark for native KV-cache modes.

Example:
  python -m medha_local_llm.bench_inference --checkpoint ./checkpoint.pt --device cuda --new-tokens 128
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from medha_local_llm.model import load_checkpoint


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * fraction))))]


def _cache_bytes(config, batch: int, sequence: int, dtype: torch.dtype) -> int:
    return 2 * config.n_layers * batch * config.n_kv_heads * sequence * config.head_dim * torch.tensor([], dtype=dtype).element_size()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Nivaru native KV-cache storage modes.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--prompt", default="Explain how a transformer uses grouped-query attention.")
    parser.add_argument("--new-tokens", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.new_tokens < 1 or args.warmup < 0 or args.repeats < 1:
        parser.error("new-tokens and repeats must be positive; warmup cannot be negative.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable.")
    device = torch.device(args.device)
    model, tokenizer = load_checkpoint(args.checkpoint, device)
    tokens = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long, device=device)
    if tokens.shape[1] + args.new_tokens > model.config.block_size:
        parser.error("Prompt plus output exceeds the checkpoint context window.")

    modes = {
        "none": None,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "device": str(device),
        "prompt_tokens": int(tokens.shape[1]),
        "requested_new_tokens": args.new_tokens,
        "results": {},
    }
    model.eval()
    for name, cache_dtype in modes.items():
        timings: list[float] = []
        generated_counts: list[int] = []
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        with torch.inference_mode():
            for iteration in range(args.warmup + args.repeats):
                _sync(device)
                start = time.perf_counter()
                output = model.generate(
                    tokens, max_new_tokens=args.new_tokens, temperature=0.7, top_p=0.9,
                    eos_token_id=tokenizer.eos_token_id, cache_dtype=cache_dtype,
                )
                _sync(device)
                elapsed = time.perf_counter() - start
                if iteration >= args.warmup:
                    timings.append(elapsed)
                    generated_counts.append(int(output.shape[1] - tokens.shape[1]))
        effective_dtype = cache_dtype or next(model.parameters()).dtype
        # none uses a preallocated cache at block_size capacity; compressed modes
        # retain a dynamic cache, so report their requested output upper bound.
        cache_sequence = model.config.block_size if cache_dtype is None else tokens.shape[1] + args.new_tokens
        report["results"][name] = {
            "latency_seconds_p50": statistics.median(timings),
            "latency_seconds_p95": _percentile(timings, 0.95),
            "generated_tokens_per_second": (
                sum(generated_counts) / sum(timings) if sum(timings) else 0.0
            ),
            "kv_cache_bytes_estimate": _cache_bytes(model.config, 1, cache_sequence, effective_dtype),
            "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "generated_tokens": generated_counts,
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
