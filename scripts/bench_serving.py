"""Measure first-token latency and output speed at several local server loads."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import statistics
import time
from pathlib import Path

from backend.medha_brain import GenerationParams
from evals.capability.inference import CheckpointError, NativeCheckpoint, measure
from evals.capability.runner import make_brain


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--brain", choices=("openai_compat", "medha"), default="openai_compat")
    parser.add_argument("--out", default="reports/serving.json")
    parser.add_argument("--requests-per-worker", type=int, default=3)
    parser.add_argument("--checkpoint-sha256", help="Pin the local Medha checkpoint.")
    args = parser.parse_args(argv)
    if args.requests_per_worker < 1:
        parser.error("--requests-per-worker must be positive")
    try:
        brain = make_brain(args.brain, args.model, checkpoint_sha256=args.checkpoint_sha256)
        brain.warmup()
    except CheckpointError as exc:
        parser.error(str(exc))
    native = isinstance(brain, NativeCheckpoint)
    params = GenerationParams(max_tokens=128, temperature=0.2, top_p=0.9)
    messages = [{"role": "user", "content": "Explain how to check a simple engineering calculation."}]
    if native:
        # Include the system role required by chat's prompt budget.
        from evals.capability.runner import SYSTEM
        messages.insert(0, {"role": "system", "content": SYSTEM})

    def sample(_: int) -> dict:
        try:
            output = measure(brain, messages, params)
        except CheckpointError:
            raise
        except Exception as exc:
            return {"status": type(exc).__name__}
        count = output.generated_ids if native else len(output.answer) / 4
        return {"status": "ok", "first_token_seconds": output.first,
                "tokens": count, "rate": count / output.elapsed}

    data = {"model": args.model, "brain": args.brain, "concurrency": {},
            "scope": "in_process_native" if native else "served_provider",
            "token_unit": "decoder_ids_including_stop" if native else "estimated_characters_divided_by_four"}
    if native:
        data.update(native=brain.receipt, generation=brain.policy(params))
    for concurrency in (1, 2, 4):
        count = concurrency * args.requests_per_worker
        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            try:
                results = list(pool.map(sample, range(count)))
            except CheckpointError as exc:
                parser.error(str(exc))
        elapsed = max(0.000001, time.perf_counter() - started)
        successful = [row for row in results if row["status"] == "ok"]
        first_tokens = [float(row["first_token_seconds"]) for row in successful]
        rates = [float(row["rate"]) for row in successful]
        data["concurrency"][str(concurrency)] = {
            "requests": count, "errors": count - len(successful),
            "wall_seconds": round(elapsed, 6),
            "aggregate_tokens_per_second": round(sum(row["tokens"] for row in successful) / elapsed, 3),
            "total_output_tokens": sum(row["tokens"] for row in successful),
            "time_to_first_token_p50_seconds": round(statistics.median(first_tokens), 6) if first_tokens else None,
            "time_to_first_token_p95_seconds": (
                round(sorted(first_tokens)[math.ceil(0.95 * len(first_tokens)) - 1], 6) if first_tokens else None
            ),
            "tokens_per_second_mean": round(statistics.mean(rates), 3) if rates else 0.0,
        }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Wrote serving measurements to {output}")
    return int(any(row["errors"] for row in data["concurrency"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
