"""Run original capability tasks against the configured replaceable brain."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from backend.config import Settings
from backend.medha_brain import Brain, GenerationParams, OpenAICompatBrain, build_brain
from evals.capability.bank import load_tasks
from evals.capability.checkers import check_answer
from evals.capability.inference import CheckpointError, NativeCheckpoint, Sample, measure

SYSTEM = "You are a helpful, honest assistant. Follow the user instructions. Do not invent facts."
GENERATION = GenerationParams(max_tokens=512, temperature=0.0, top_p=1.0)


def _wilson(passed: int, total: int) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    z = 1.96
    p = passed / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def _rss_peak_mb() -> float | None:
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return value / (1024 * 1024) if value > 10_000_000 else value / 1024
    except (ImportError, AttributeError, OSError):
        return None


def _complete_bank(rows: list[dict]) -> bool:
    expected = [(task["id"], task["category"]) for task in load_tasks()]
    return [(r.get("id"), r.get("category")) for r in rows] == expected


def benchmark_digest(task_list: list[dict], generation: dict, *, native: bool) -> str:
    scoring = {
        name: Path(__file__).with_name(name).read_text(encoding="utf-8")
        for name in ("runner.py", "inference.py", "checkers.py", "sandbox.py", "markup.py", "bar.json")
    }
    if native:
        root = Path(__file__).resolve().parents[2]
        for name in ("backend/app/services/native_model.py", "backend/app/services/model_context.py",
                     "medha_local_llm/model.py", "medha_local_llm/unified.py",
                     "medha_local_llm/science_planner.py", "medha_local_llm/science_mathcheck.py",
                     "medha_local_llm/cpu_decode.py", "medha_local_llm/field_pointer.py",
                     "medha_local_llm/span_pointer.py", "medha_local_llm/word_pointer.py",
                     "medha_local_llm/tokenizer.py"):
            scoring[name] = (root / name).read_text(encoding="utf-8")
    benchmark = {"tasks": task_list, "system": SYSTEM, "generation": generation, "scoring": scoring}
    return hashlib.sha256(json.dumps(benchmark, sort_keys=True).encode("utf-8")).hexdigest()


def validate_evidence(report: dict[str, Any]) -> None:
    """Reject stale, incomplete or internally inconsistent results before using summary rates."""
    tasks = load_tasks()
    expected = {task["id"]: task for task in tasks}
    rows = report.get("results")
    if (not isinstance(rows, list) or len(rows) != len(tasks) or report.get("task_count") != len(rows)
            or not all(isinstance(r, dict) and isinstance(r.get("id"), str) for r in rows)
            or {r["id"] for r in rows} != expected.keys()):
        raise ValueError("Expected the complete starter task bank")
    native = report.get("provider") == "medha"
    generation = report.get("generation")
    if (not isinstance(generation, dict)
            or report.get("benchmark_sha256") != benchmark_digest(tasks, generation, native=native)):
        raise ValueError("Report does not match the current task bank and scoring rules")
    passed: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    for row in rows:
        task = expected[row["id"]]
        count = len(task["turns"]) if task["checker"] == "multi_turn" else 1
        if (task["category"] != row.get("category") or type(row.get("passed")) is not bool
                or type(row.get("turns_answered")) is not int or row["turns_answered"] != count
                or row.get("error_type", "") is not None or not isinstance(row.get("checker_note"), str)
                or "worker unavailable:" in row["checker_note"]):
            raise ValueError("Incomplete, unscorable or invalid task result")
        if native:
            trimmed = row.get("turns_with_history_trimmed")
            if type(trimmed) is not int or not 0 <= trimmed < count or (trimmed and row["passed"]):
                raise ValueError("Missing or contradictory native history evidence")
        passed[task["category"]] += int(row["passed"])
        totals[task["category"]] += 1
    categories = report.get("categories")
    if not isinstance(categories, dict) or categories.keys() != totals.keys():
        raise ValueError("Expected a summary for every scored category")
    for category, total in totals.items():
        score = categories[category]
        if (not isinstance(score, dict) or score.get("total") != total
                or score.get("passed") != passed[category] or type(score.get("rate")) is not float
                or score["rate"] != passed[category] / total):
            raise ValueError("Category summary does not agree with the task results")


def thresholds() -> dict[str, float]:
    return json.loads(Path(__file__).with_name("bar.json").read_text(encoding="utf-8"))


def run_suite(brain: Brain | NativeCheckpoint, tasks: list[dict] | None = None) -> dict[str, Any]:
    task_list = load_tasks() if tasks is None else tasks
    native = isinstance(brain, NativeCheckpoint)
    generation = brain.policy(GENERATION) if native else asdict(GENERATION)
    if isinstance(brain, OpenAICompatBrain):
        generation["max_tokens"] = min(GENERATION.max_tokens, brain.max_output_tokens)
        if not brain.send_sampling_parameters:
            del generation["temperature"], generation["top_p"]
    benchmark_sha256 = benchmark_digest(task_list, generation, native=native)
    results = []
    review_samples = []
    answer_counts: Counter[bytes] = Counter()
    latencies: list[float] = []
    token_rates: list[float] = []
    for task in task_list:
        messages = [{"role": "system", "content": SYSTEM}]
        samples: list[Sample] = []
        error = None
        generated = ""
        started = time.perf_counter()
        try:
            multi = task["checker"] == "multi_turn"
            for turn in task["turns"] if multi else [task["prompt"]]:
                messages.append({"role": "user", "content": turn})
                sample = measure(brain, messages, GENERATION)
                samples.append(sample)
                generated = sample.answer
                messages.append({"role": "assistant", "content": generated})
            if multi:
                passed = generated.strip() == task["expected"]
                reason = "" if passed else "final answer did not retain the scripted details"
                # A lucky final answer cannot demonstrate retention of turns that never reached the decoder.
                if any(sample.dropped_turns for sample in samples):
                    passed, reason = False, "native context omitted earlier turns"
            else:
                passed, reason = check_answer(task, generated)
                if "worker unavailable:" in reason:
                    passed, error = False, "WorkerUnavailable"
            total_latency = sum(s.elapsed for s in samples)
        except CheckpointError:
            raise
        except Exception as exc:
            passed, reason, error = False, "brain or checker raised an error", type(exc).__name__
            total_latency = time.perf_counter() - started
        latencies.append(total_latency)
        count = sum(s.generated_ids or 0 for s in samples) if native else sum(len(s.answer) for s in samples) / 4
        rate = count / max(total_latency, 0.000001)
        if samples:
            token_rates.append(rate)
        row = {
            "id": task["id"], "category": task["category"], "passed": bool(passed),
            "latency_seconds": round(total_latency, 6),
            "time_to_first_token_seconds": round(samples[0].first, 6) if samples else None,
            "turns_answered": len(samples),
            "error_type": error, "checker_note": reason,
        }
        if native:
            row.update(
                checkpoint_sha256=samples[0].checkpoint_sha256 if samples else None,
                input_ids=sum(s.input_ids or 0 for s in samples),
                generated_ids=count, generated_ids_per_second=round(rate, 3),
                turns_with_history_trimmed=sum(s.dropped_turns > 0 for s in samples),
            )
        else:
            row["estimated_tokens_per_second"] = round(rate, 3)
        results.append(row)
        # Detect a constant fallback without publishing text or per-answer hashes.
        if generated and error in (None, "WorkerUnavailable"):
            answer_counts[hashlib.sha256(generated.encode("utf-8")).digest()] += 1
        if generated and task["category"] == "summarise_rewrite_translate":
            review_samples.append({"task_id": task["id"], "prompt": task["prompt"],
                                   "model_output": generated, "rating_1_to_5": "", "notes": ""})
    categories = sorted({task["category"] for task in task_list})
    summary = {}
    for category in categories:
        rows = [row for row in results if row["category"] == category]
        passed = sum(row["passed"] for row in rows)
        low, high = _wilson(passed, len(rows))
        summary[category] = {"passed": passed, "total": len(rows), "rate": passed / len(rows), "wilson_95": [low, high]}
    ordered = sorted(latencies)
    def percentile(p: float) -> float:
        if not ordered:
            return 0.0
        index = max(0, math.ceil(p * len(ordered)) - 1)
        return ordered[index]
    rate_key = "generated_ids_per_second_mean" if native else "estimated_tokens_per_second_mean"
    return {
        **({"native": brain.receipt} if native else {}),
        "unscored": sum(row["error_type"] is not None for row in results),
        "complete_bank": _complete_bank(results),
        "final_answers": {"count": answer_counts.total(), "distinct": len(answer_counts),
                          "most_frequent_count": max(answer_counts.values(), default=0)},
        "benchmark_sha256": benchmark_sha256,
        "generation": generation,
        "task_count": len(results), "categories": summary, "latency_seconds": {
            "p50": percentile(0.50), "p95": percentile(0.95), "mean": statistics.mean(latencies) if latencies else 0.0,
        },
        rate_key: statistics.mean(token_rates) if token_rates else 0.0,
        "peak_rss_mb": _rss_peak_mb(), "results": results, "review_samples": review_samples[:30],
    }


def _markdown(model: str, report: dict[str, Any], category_bar: dict[str, float]) -> str:
    lines = [f"# Capability report for {model}", "", f"Ran {report['task_count']} tasks.", "",
             "| Category | Pass rate | 95% Wilson interval | Gate |", "|---|---:|---:|---:|"]
    for category, values in report["categories"].items():
        threshold = category_bar.get(category)
        gate = "n/a" if threshold is None else ("PASS" if values["rate"] >= threshold else "BELOW BAR")
        low, high = values["wilson_95"]
        lines.append(f"| {category} | {values['passed']}/{values['total']} ({values['rate']:.1%}) "
                     f"| {low:.1%}–{high:.1%} | {gate} |")
    latency = report["latency_seconds"]
    if counts := report.get("final_answers"):
        lines += ["", f"Received {counts['count']} final answers with {counts['distinct']} distinct texts. "
                  f"The most frequent answer appeared {counts['most_frequent_count']} times."]
    if receipt := report.get("native"):
        trimmed = sum(row.get("turns_with_history_trimmed", 0) for row in report["results"])
        lines.append(f"Earlier context was omitted on {trimmed} turns. Affected tasks count as failures.")
        lines += ["", f"Native {receipt['format']} checkpoint `{receipt['checkpoint_sha256']}`",
                  f"Measured in process on {receipt['device']}. The chat server and its queue were bypassed.",
                  f"Mean decoder rate across answered tasks was {report['generated_ids_per_second_mean']:.2f} IDs/s, "
                  "including stop IDs and drafts the planner may replace."]
    else:
        lines += ["", f"Estimated output was {report['estimated_tokens_per_second_mean']:.2f} tokens/s."]
    lines += [f"Task latency p50 {latency['p50']:.3f}s and p95 {latency['p95']:.3f}s.",
              f"Unscored tasks counted against the thresholds — {report.get('unscored', 0)}.",
              f"Peak process RSS in MB — {report['peak_rss_mb']} (null means unavailable).", "",
              "The 95% Wilson interval is descriptive. These results cannot establish parity with another product."]
    if gate := report.get("release_gate") or report.get("checkpoint_gate"):
        lines.extend(["", "Automated capability gate: " + ("PASS" if gate["passed"] else "FAIL")])
        lines.extend(f"- {failure}" for failure in gate["failures"])
    return "\n".join(lines) + "\n"


def _review_cell(value: str) -> str:
    # A generated formula must stay text when the reviewer opens the CSV.
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value


def write_report(model: str, output_dir: str | Path, report: dict[str, Any], *,
                 release_gate: bool = False, checkpoint_gate: bool = False) -> Path:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    bar = thresholds()
    report["model"] = model
    report["thresholds"] = bar
    if release_gate or checkpoint_gate:
        failures = []
        if checkpoint_gate:
            receipt = report.get("native", {})
            digest = receipt.get("checkpoint_sha256")
            if (not digest or not receipt.get("pinned") or report.get("provider") != "medha"
                    or any(row.get("checkpoint_sha256") != digest for row in report["results"])):
                failures.append("Native checkpoint identity was not confirmed for every task")
        if release_gate and report.get("provider") != "openai_compat":
            failures.append("A served release gate requires a served provider")
        try:
            validate_evidence(report)
        except ValueError as exc:
            failures.append(str(exc))
        else:
            for category, threshold in bar.items():
                score = report["categories"][category]
                if score["rate"] < threshold:
                    failures.append(f"{category} scored {score['rate']:.1%} (required {threshold:.1%})")
        key = "checkpoint_gate" if checkpoint_gate else "release_gate"
        report[key] = {"passed": not failures, "failures": failures}
    metrics = {key: value for key, value in report.items() if key != "review_samples"}
    metrics["review_sample_count"] = len(report.get("review_samples", []))
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (directory / "report.md").write_text(_markdown(model, report, bar), encoding="utf-8")
    with (directory / "human_review.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("task_id", "prompt", "model_output", "rating_1_to_5", "notes"))
        writer.writeheader()
        for sample in report.get("review_samples", []):
            writer.writerow({key: _review_cell(value) for key, value in sample.items()})
    comparison = []
    for path in sorted(directory.parent.glob("*/metrics.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (isinstance(record, dict) and record.get("model") and report.get("benchmark_sha256")
                and record.get("provider") == report.get("provider")
                and record.get("benchmark_sha256") == report["benchmark_sha256"]
                and record.get("complete_bank") is True and record.get("unscored") == 0):
            try:
                validate_evidence(record)
            except ValueError:
                continue
            comparison.append(record)
    lines = ["# Model comparison", "",
             "Only complete runs with the current provider and benchmark fingerprint appear here.",
             "", "| Model | " + " | ".join(bar) + " |", "|---|" + "---:|" * len(bar)]
    for record in comparison:
        scores = [f"{record.get('categories', {}).get(category, {}).get('rate', 0):.1%}" for category in bar]
        digest = record.get("native", {}).get("checkpoint_sha256", "")
        label = str(record["model"]) + (f" ({digest[:12]})" if digest else "")
        lines.append("| " + label + " | " + " | ".join(scores) + " |")
    (directory.parent / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return directory


def make_brain(provider: str, model: str | None, *, send_sampling_parameters: bool = True,
               checkpoint_sha256: str | None = None) -> Brain | NativeCheckpoint:
    if provider == "medha":
        return NativeCheckpoint(checkpoint_sha256)
    if checkpoint_sha256 is not None:
        raise CheckpointError("A checkpoint SHA-256 requires --brain medha.")
    settings = Settings.from_env()
    settings = replace(settings, brain_provider=provider, brain_model=model or settings.brain_model)
    if provider == "stub":
        settings = replace(settings, brain_model="stub")
    settings.validate()
    return build_brain(settings, send_sampling_parameters=send_sampling_parameters)
