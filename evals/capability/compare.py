"""Compare two real-model capability reports on matching tasks."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

from evals.capability.gate import below_bar, thresholds, validated_scores


def _task_scores(report: dict[str, Any], label: str) -> dict[str, tuple[str, bool]]:
    gate = report.get("release_gate")
    if not isinstance(gate, dict) or type(gate.get("passed")) is not bool:
        raise ValueError(f"{label} must be a release-gate report from a served model")
    try:
        scores = validated_scores(report)
    except ValueError as exc:
        raise ValueError(f"{label} has invalid evidence: {exc}") from exc
    bar = thresholds()
    if report.get("thresholds") != bar:
        raise ValueError(f"{label} does not use the current release thresholds")
    if gate["passed"] and below_bar(report, bar):
        raise ValueError(f"{label} claims a pass below the release thresholds")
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
    if candidate["model"].strip() == baseline["model"].strip():
        raise ValueError("Candidate and baseline must have distinct model names")

    categories: dict[str, dict[str, int]] = {}
    for task_id, (category, candidate_passed) in candidate_scores.items():
        _, baseline_passed = baseline_scores[task_id]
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
    passes_gate = candidate["release_gate"]["passed"]
    return {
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
