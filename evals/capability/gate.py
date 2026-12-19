"""Validate the release evidence before scoring or pairing model runs."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from evals.capability.bank import load_tasks


def thresholds() -> dict[str, float]:
    return json.loads(Path(__file__).with_name("bar.json").read_text(encoding="utf-8"))


def validated_scores(report: dict[str, Any]) -> dict[str, tuple[str, bool]]:
    """Both models can lose the same tasks. Check each against the original bank."""
    model = report.get("model")
    if report.get("provider") != "openai_compat" or not isinstance(model, str) or not model.strip():
        raise ValueError("Release evidence requires a named served model")
    expected = {task["id"]: task["category"] for task in load_tasks()}
    rows = report.get("results")
    if (not isinstance(rows, list) or len(rows) != len(expected)
            or report.get("task_count") != len(expected)):
        raise ValueError("Incomplete capability task bank")
    scores = {}
    totals: Counter[str] = Counter()
    passes: Counter[str] = Counter()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid task result")
        task_id, category = row.get("id"), row.get("category")
        if (not isinstance(task_id, str) or task_id in scores or task_id not in expected
                or category != expected[task_id] or type(row.get("passed")) is not bool):
            raise ValueError("Unknown, duplicate or mislabeled task result")
        note = row.get("checker_note")
        if row.get("error_type", "") is not None or not isinstance(note, str):
            raise ValueError("Task had a provider or checker error")
        # The Docker daemon can become unavailable after the preflight succeeds.
        if "worker unavailable:" in note:
            raise ValueError("A coding worker was unavailable during scoring")
        scores[task_id] = (category, row["passed"])
        totals[category] += 1
        passes[category] += int(row["passed"])

    categories = report.get("categories")
    if not isinstance(categories, dict) or set(categories) != set(totals):
        raise ValueError("Missing or unexpected capability category")
    for name, count in totals.items():
        summary = categories[name]
        if (not isinstance(summary, dict) or summary.get("total") != count
                or summary.get("passed") != passes[name] or summary.get("rate") != passes[name] / count):
            raise ValueError(f"{name} summary disagrees with the scored tasks")
    return scores


def below_bar(report: dict[str, Any], bar: dict[str, float]) -> list[str]:
    """Apply thresholds only after checking the task-level scores."""
    categories = report["categories"]
    if set(categories) != set(bar):
        return ["Thresholds and task categories disagree"]
    failures = []
    for category, required in bar.items():
        rate = categories[category]["rate"]
        if rate < required:
            failures.append(f"{category} scored {rate:.1%} (required {required:.1%})")
    return failures
