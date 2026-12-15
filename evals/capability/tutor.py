"""Compare a continuation to the published parent without rerunning the parent."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from zipfile import ZipFile

from evals.capability import runner
from evals.capability.__main__ import _worker_failures
from evals.capability.language import LanguageBrain, aggregate, partition
from medha_local_llm.language_adapter import merge
from medha_local_llm.tutor import PARENT

ARCHIVE = "1990949d7705aea7a0661e2c1175543d4c7a2fb985795e9e2be10ed8f325d2c4"
PARTS = 8


def original(archive: Path, index: int) -> dict:
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE:
        raise ValueError("Unexpected benchmark archive.")
    with ZipFile(archive) as bundle:
        part = json.loads(bundle.read(f"benchmark/parts/part-{index}.json"))
    if part["adapter_sha256"] != PARENT or part["index"] != index or part["count"] != PARTS:
        raise ValueError("Unexpected parent or partition.")
    return part


def pair(part: dict, report: dict, digest: str, truncated: int) -> dict:
    if report["benchmark_sha256"] != part["fingerprint"]:
        raise ValueError("Benchmark or generation settings changed. Rerun both models.")
    fields = ("id", "category", "passed", "error_type", "checker_note")
    return {
        "index": part["index"], "count": PARTS, "fingerprint": part["fingerprint"],
        "parent_sha256": PARENT, "adapter_sha256": digest,
        "base_truncated": part["adapter_truncated"], "adapter_truncated": truncated,
        "before": part["after"],
        "after": [{key: row[key] for key in fields} for row in report["results"]],
    }


def measure(archive: Path, checkpoint: Path, digest: str, index: int) -> dict:
    tasks = partition(index, PARTS)
    part = original(archive, index)
    if any(t.get("language") in ("python", "javascript") for t in tasks):
        # A cold Docker daemon can miss the start-up deadline. Never retry scored tasks.
        for attempt in range(3):
            if not _worker_failures():
                break
            if attempt < 2:
                time.sleep(3)
        else:
            raise RuntimeError("Prepared isolated workers are required.")
    brain = LanguageBrain(checkpoint, digest)
    merge(brain.net, brain.adapter)
    report = runner.run_suite(brain, tasks)
    return pair(part, report, digest, brain.truncated)


def compare(archive: Path, directory: Path) -> dict:
    parts = [json.loads(p.read_text()) for p in directory.rglob("part-*.json")]
    if len(parts) != PARTS:
        raise ValueError("Incomplete comparison.")
    for part in parts:
        old = original(archive, part["index"])
        if (part["parent_sha256"] != PARENT or part["fingerprint"] != old["fingerprint"]
                or part["before"] != old["after"] or part["base_truncated"] != old["adapter_truncated"]):
            raise ValueError("Parent mismatch.")
    report = aggregate(parts)
    report["parent_truncated"] = report.pop("base_truncated")
    return {**report, "parent_sha256": PARENT, "before_model": "published parent adapter",
            "after_model": "continued adapter", "baseline_archive_sha256": ARCHIVE}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--index", type=int)
    parser.add_argument("--aggregate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.aggregate:
        result = compare(args.archive, args.aggregate)
        print(json.dumps(result, indent=2))
    elif args.checkpoint and args.sha256 and args.index is not None:
        result = measure(args.archive, args.checkpoint, args.sha256, args.index)
    else:
        parser.error("Specify the checkpoint, digest and index, or --aggregate.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
