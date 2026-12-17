"""Run the existing task bank in CPU partitions and apply its unmodified release bars."""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import time

from backend.app.core.foundation import PROFILES
from backend.medha_brain import OpenAICompatBrain
from evals.capability import runner
from evals.capability.__main__ import _worker_failures
from evals.capability.bank import load_tasks
from evals.capability.compare import compare

PARTS = 4
LOCAL = "http://127.0.0.1:11434"


def fingerprint(tasks: list[dict]) -> str:
    # Match runner.run_suite without editing runner.py, which itself is part of the fingerprint.
    files = ("runner.py", "checkers.py", "sandbox.py", "bar.json")
    spec = {"tasks": tasks, "system": runner.SYSTEM, "generation": asdict(runner.GENERATION),
            "scoring": {name: Path(runner.__file__).with_name(name).read_text(encoding="utf-8") for name in files}}
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def verify(profile: str) -> None:
    from app.services import ai
    if (ai.settings.foundation_profile != profile or ai.settings.ai_base_url != LOCAL
            or asyncio.run(ai.ChatReadiness().check()) != "registered"):
        raise RuntimeError("The local model or its manifest did not match the requested profile.")


def measure(profile: str, index: int) -> dict:
    if index not in range(PARTS):
        raise ValueError("Invalid partition")
    for attempt in range(3):
        if not _worker_failures():
            break
        if attempt < 2:
            time.sleep(3)
    else:
        raise RuntimeError("Both isolated coding workers must be available.")
    verify(profile)
    item = PROFILES[profile]
    brain = OpenAICompatBrain(LOCAL + "/v1", item.model, timeout=180, retries=0)
    brain.warmup()
    result = runner.run_suite(brain, load_tasks()[index::PARTS])
    verify(profile)
    return {"index": index, "profile": profile, "manifest_sha256": item.digest,
            "model": item.model, "benchmark_sha256": result["benchmark_sha256"],
            "generation": result["generation"], "results": result["results"]}


def combine(profile: str, parts: list[dict]) -> dict:
    tasks = load_tasks()
    model = PROFILES[profile]
    generation = asdict(runner.GENERATION)
    if len(parts) != PARTS or {p["index"] for p in parts} != set(range(PARTS)):
        raise ValueError("Missing or duplicate partition")
    scores = {}
    for part in parts:
        expected = tasks[part["index"]::PARTS]
        if (part["profile"] != profile or part["model"] != model.model
                or part["manifest_sha256"] != model.digest or part["generation"] != generation
                or part["benchmark_sha256"] != fingerprint(expected)):
            raise ValueError("Mismatched model, generation settings or task bank")
        for task, row in zip(expected, part["results"], strict=True):
            if (row["id"] != task["id"] or row["category"] != task["category"]
                    or type(row["passed"]) is not bool or row["error_type"] is not None
                    or "worker unavailable" in row["checker_note"] or row["id"] in scores):
                raise ValueError("Invalid or unscorable task")
            scores[task["id"]] = row
    rows = [scores[t["id"]] for t in tasks]
    groups = {}
    for category in sorted({t["category"] for t in tasks}):
        subset = [r for r in rows if r["category"] == category]
        passed = sum(r["passed"] for r in subset)
        total = len(subset)
        groups[category] = {"passed": passed, "total": total, "rate": passed / total,
                            "wilson_95": list(runner._wilson(passed, total))}
    times = sorted(r["latency_seconds"] for r in rows)
    return {
        "provider": "openai_compat", "model": model.model, "manifest_sha256": model.digest,
        "benchmark_sha256": fingerprint(tasks), "generation": generation, "results": rows,
        "task_count": len(rows), "categories": groups, "peak_rss_mb": None,
        "latency_seconds": {"p50": times[math.ceil(len(times)*.50)-1], "p95": times[math.ceil(len(times)*.95)-1],
                            "mean": mean(times)},
        "estimated_tokens_per_second_mean": mean(r["estimated_tokens_per_second"] for r in rows),
    }


def summarize(directory: Path, output: Path) -> None:
    reports = {}
    for profile, config in PROFILES.items():
        parts = [json.loads(p.read_text()) for p in directory.rglob(f"{profile}-*.json")]
        result = combine(profile, parts)
        runner.write_report(config.model, output/profile, result, release_gate=True)
        reports[profile] = result
        print(profile, sum(row["passed"] for row in result["results"]), "/", result["task_count"])
        for key, values in result["categories"].items():
            print(key, values["passed"], "/", values["total"])
        print("Automated capability gate", result["release_gate"])
    # Declare the 4B instruction model as the candidate before scoring. Report both
    # even if neither passes. No workflow step changes the deployed model.
    paired = compare(reports["qwen3-4b"], reports["qwen25-7b"])
    (output/"paired.json").write_text(json.dumps(paired, indent=2, allow_nan=False) + "\n")
    print("Paired results", paired["overall"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--index", type=int, choices=range(PARTS))
    parser.add_argument("--aggregate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.aggregate:
        summarize(args.aggregate, args.out)
    elif args.profile and args.index is not None:
        result = measure(args.profile, args.index)
        args.out.mkdir(exist_ok=True, parents=True)
        path = args.out / f"{args.profile}-{args.index}.json"
        with path.open("x") as stream:
            json.dump(result, stream, allow_nan=False)
    else:
        parser.error("Specify --profile and --index, or --aggregate")


if __name__ == "__main__":
    main()
