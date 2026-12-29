"""Compare two real-model capability reports on matching tasks."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

from evals.capability.runner import thresholds, validate_evidence


def _task_scores(report: dict[str, Any], label: str) -> dict[str, tuple[str, bool]]:
    model = report.get("model")
    native = report.get("provider") == "medha"
    gate = report.get("checkpoint_gate" if native else "release_gate")
    if (report.get("provider") not in ("medha", "openai_compat") or not isinstance(model, str) or not model.strip()
            or not isinstance(gate, dict) or type(gate.get("passed")) is not bool):
        raise ValueError(f"{label} must be a served or pinned native gate report")
    if native:
        receipt = report.get("native")
        if (not isinstance(receipt, dict) or receipt.get("pinned") is not True
                or not re.fullmatch(r"[0-9a-f]{64}", str(receipt.get("checkpoint_sha256")))):
            raise ValueError(f"{label} does not identify a pinned checkpoint")
    validate_evidence(report)
    actual = all(report["categories"][name]["rate"] >= cut for name, cut in thresholds().items())
    if gate["passed"] and (not actual or gate.get("failures") != []):
        raise ValueError(f"{label} claims a gate pass unsupported by the results")
    scores: dict[str, tuple[str, bool]] = {}
    rows = report.get("results")
    if not isinstance(rows, list) or not rows or len(rows) != report.get("task_count"):
        raise ValueError(f"{label} has incomplete task results")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{label} has an invalid task result")
        task_id, category = row.get("id"), row.get("category")
        if (not isinstance(task_id, str) or not task_id or task_id in scores
                or not isinstance(category, str) or not category or type(row.get("passed")) is not bool):
            raise ValueError(f"{label} has an invalid or duplicate task result")
        if native and row.get("checkpoint_sha256") != receipt["checkpoint_sha256"]:
            raise ValueError(f"{label} contains a task from a different checkpoint")
        note = row.get("checker_note")
        if not isinstance(note, str) or "worker unavailable:" in note or row.get("error_type", "") is not None:
            raise ValueError(f"{label} has an unscorable task")
        scores[task_id] = (category, row["passed"])
    return scores


def compare(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(candidate, dict) or not isinstance(baseline, dict):
        raise ValueError("Expected two JSON report objects")
    fingerprint = candidate.get("benchmark_sha256")
    if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        raise ValueError("Candidate is missing a valid benchmark fingerprint")
    if fingerprint != baseline.get("benchmark_sha256"):
        raise ValueError("Reports use different tasks, request settings, or scoring rules")
    candidate_scores = _task_scores(candidate, "Candidate")
    baseline_scores = _task_scores(baseline, "Baseline")
    if candidate["provider"] != baseline["provider"]:
        raise ValueError("Reports use different inference paths")
    native = candidate["provider"] == "medha"
    if native and candidate["native"]["checkpoint_sha256"] == baseline["native"]["checkpoint_sha256"]:
        raise ValueError("Cannot compare two aliases of the same checkpoint")
    if candidate["model"] == baseline["model"]:
        raise ValueError("Candidate and baseline must have distinct model names")
    if candidate_scores.keys() != baseline_scores.keys():
        raise ValueError("Reports contain different task IDs")

    categories: dict[str, dict[str, int]] = {}
    for task_id, (category, candidate_passed) in candidate_scores.items():
        other_category, baseline_passed = baseline_scores[task_id]
        if category != other_category:
            raise ValueError(f"Reports disagree on the category for {task_id}")
        counts = categories.setdefault(category, {"wins": 0, "losses": 0, "ties": 0})
        if candidate_passed == baseline_passed:
            counts["ties"] += 1
        else:
            counts["wins" if candidate_passed else "losses"] += 1
    totals = {key: sum(counts[key] for counts in categories.values()) for key in ("wins", "losses", "ties")}
    wins, losses = totals["wins"], totals["losses"]
    differing = wins + losses
    # Exact one-sided sign test on discordant pairs under equal performance.
    p_value = sum(math.comb(differing, count) for count in range(wins, differing + 1)) / 2**differing
    regressions = sorted(category for category, counts in categories.items() if counts["wins"] < counts["losses"])
    passes_gate = candidate["checkpoint_gate" if native else "release_gate"]["passed"]
    return {
        **({"candidate_sha256": candidate["native"]["checkpoint_sha256"],
            "baseline_sha256": baseline["native"]["checkpoint_sha256"]} if native else {}),
        "candidate_model": candidate["model"], "baseline_model": baseline["model"],
        "benchmark_sha256": fingerprint, "task_count": len(candidate_scores),
        "overall": totals, "categories": categories,
        "one_sided_p_value": p_value, "observed_category_regressions": regressions,
        "candidate_passed_capability_gate": passes_gate,
        "candidate_win_on_task_bank": passes_gate and wins > losses and p_value <= 0.05 and not regressions,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path, help="Candidate metrics.json")
    parser.add_argument("baseline", type=Path, help="Baseline metrics.json")
    args = parser.parse_args(argv)
    try:
        candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        result = compare(candidate, baseline)
    except (OSError, ValueError) as exc:
        print(f"Cannot compare reports ({exc})", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["candidate_win_on_task_bank"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
