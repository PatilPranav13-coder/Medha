"""Measure a trained Medha adapter on the unmodified capability bank offline."""
from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from dataclasses import asdict
import json
from pathlib import Path

import torch

from backend.medha_brain import GenerationParams, Message
from evals.capability import runner
from evals.capability.__main__ import _worker_failures
from evals.capability.bank import load_tasks
from medha_local_llm.language_adapter import merge, read_adapter
from medha_local_llm.qwen import BASE, REVISION, load_base


class LanguageBrain:
    """Greedy evaluation with the original system message and full history."""

    def __init__(self, checkpoint: Path, digest: str):
        self.net, self.codec = load_base(checkpoint.parent)
        self.adapter = read_adapter(checkpoint, self.net, digest)
        self.truncated = 0

    def health(self) -> bool:
        return True

    def warmup(self) -> None:
        self.net.eval()

    def generate_stream(self, messages: Sequence[Message], params: GenerationParams) -> Iterator[str]:
        ids = self.codec.encode_chat(messages, add_assistant_prompt=True)
        if len(ids) + params.max_tokens > self.net.config.block_size:
            raise ValueError("This turn cannot retain the entire prompt and reply budget.")
        if params.temperature != 0.:
            raise ValueError("This benchmark measures greedy generation.")
        eos = self.codec.eos_token_id
        output = self.net.generate(torch.tensor([ids]), params.max_tokens, temperature=1.,
                                   top_k=1, top_p=params.top_p, eos_token_id=eos)
        suffix = output[0, len(ids):].tolist()
        self.truncated += int(eos not in suffix)
        yield self.codec.decode(suffix)


def partition(index: int, count: int) -> list[dict]:
    tasks = load_tasks()
    if not 0 <= index < count <= len(tasks):
        raise ValueError("Invalid task partition.")
    return tasks[index::count]


def run(checkpoint: Path, digest: str, index: int, count: int) -> dict:
    tasks = partition(index, count)
    if any(t.get("language") in ("python", "javascript") for t in tasks) and _worker_failures():
        raise RuntimeError("Prepared, isolated Python and JavaScript workers are required.")
    brain = LanguageBrain(checkpoint, digest)
    before = runner.run_suite(brain, tasks)
    base_truncated = brain.truncated
    brain.truncated = 0
    merge(brain.net, brain.adapter)
    after = runner.run_suite(brain, tasks)
    if before["benchmark_sha256"] != after["benchmark_sha256"]:
        raise ValueError("The benchmark changed during evaluation.")
    # This implementation decodes each turn in one call. The generic
    # runner's streaming timings would misrepresent first-token latency.
    def scores(report: dict) -> list[dict]:
        fields = ("id", "category", "passed", "error_type", "checker_note")
        return [{key: row[key] for key in fields} for row in report["results"]]

    return {
        "index": index, "count": count, "adapter_sha256": digest,
        "fingerprint": after["benchmark_sha256"], "base_truncated": base_truncated,
        "adapter_truncated": brain.truncated,
        "before": scores(before), "after": scores(after),
    }


def aggregate(parts: list[dict]) -> dict:
    """Require a matched pair for every task, with no missing or failed calls."""
    if not parts or {p["index"] for p in parts} != set(range(len(parts))):
        raise ValueError("Missing or duplicate capability partition.")
    digest = parts[0]["adapter_sha256"]
    summary = {}
    for part in parts:
        if part["count"] != len(parts) or part["adapter_sha256"] != digest:
            raise ValueError("Inconsistent benchmark runs.")
        expected = partition(part["index"], len(parts))
        for task, old, new in zip(expected, part["before"], part["after"], strict=True):
            for record in (old, new):
                if (record["id"] != task["id"] or record["category"] != task["category"]
                        or type(record["passed"]) is not bool or record["error_type"] is not None
                        or "worker unavailable" in record.get("checker_note", "")):
                    raise ValueError("Invalid or unscored benchmark task.")
            cell = summary.setdefault(task["category"], {"before": 0, "after": 0, "total": 0,
                                                         "gained": 0, "lost": 0})
            cell["before"] += int(old["passed"])
            cell["after"] += int(new["passed"])
            cell["gained"] += int(new["passed"] and not old["passed"])
            cell["lost"] += int(old["passed"] and not new["passed"])
            cell["total"] += 1
    return {
        "base": BASE, "revision": REVISION, "adapter_sha256": digest,
        "generation": asdict(runner.GENERATION), "categories": summary,
        **{key: sum(t[key] for t in summary.values()) for key in ("before", "after", "total", "gained", "lost")},
        "base_truncated": sum(p["base_truncated"] for p in parts),
        "adapter_truncated": sum(p["adapter_truncated"] for p in parts),
        "partition_fingerprints": [p["fingerprint"] for p in sorted(parts, key=lambda p: p["index"])],
        "production_promotion_eligible": False,
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--sha256")
    cli.add_argument("--index", type=int, default=0)
    cli.add_argument("--count", type=int, default=1)
    cli.add_argument("--aggregate", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.aggregate:
        report = aggregate([json.loads(p.read_text()) for p in args.aggregate.rglob("part-*.json")])
        print(json.dumps(report, indent=2))
    else:
        if not args.checkpoint or not args.sha256:
            cli.error("Specify --checkpoint and --sha256 to evaluate an adapter.")
        report = run(args.checkpoint, args.sha256, args.index, args.count)
        if args.count == 1:
            report = aggregate([report])
            print(json.dumps(report, indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
