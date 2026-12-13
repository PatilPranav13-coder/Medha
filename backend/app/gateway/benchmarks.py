"""Read operator-pinned evals.capability evidence without importing the offline harness."""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

from app.gateway.models import ModelProfile

# The production image excludes the task bank and its execution workers. Accept
# only the full INT-01 bank, with the same operator-selected benchmark fingerprint.
_TOTALS = {
    "knowledge_reasoning": 60, "coding": 40, "instruction_following": 40,
    "multi_turn": 20, "summarise_rewrite_translate": 30, "safety_refusal": 20,
}
_SHA256 = re.compile("[0-9a-f]{64}")


def _unique(pairs: list[tuple[str, object]]) -> dict:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate key")
    return value


def _load(path: Path, limit: int, expected_digest: str | None = None) -> dict:
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit or (expected_digest is not None and hashlib.sha256(data).hexdigest() != expected_digest):
        raise ValueError("invalid report")
    value = json.loads(data, object_pairs_hook=_unique)
    if not isinstance(value, dict):
        raise ValueError("expected object")
    return value


def _scores(report: dict, model: str, fingerprint: str) -> dict[str, float]:
    gate = report.get("release_gate")
    rows = report.get("results")
    if (report.get("provider") != "openai_compat" or report.get("model") != model
            or report.get("benchmark_sha256") != fingerprint
            or not isinstance(gate, dict) or gate.get("passed") is not True or gate.get("failures") != []
            or not isinstance(rows, list) or type(report.get("task_count")) is not int
            or report["task_count"] != len(rows) or len(rows) != sum(_TOTALS.values())):
        return {}

    # Recompute rates from scorable, unique task rows. Never accept a claimed
    # aggregate, a stub result, or a score supplied in a user/model payload.
    seen: set[str] = set()
    totals: Counter[str] = Counter()
    passed: Counter[str] = Counter()
    for row in rows:
        if not isinstance(row, dict):
            return {}
        key, category, note = row.get("id"), row.get("category"), row.get("checker_note")
        if (not isinstance(key, str) or not key or key in seen
                or not isinstance(category, str) or category not in _TOTALS
                or not isinstance(note, str) or "worker unavailable:" in note
                or row.get("error_type", "") is not None or type(row.get("passed")) is not bool):
            return {}
        seen.add(key)
        totals[category] += 1
        passed[category] += row["passed"]

    categories = report.get("categories")
    if totals != _TOTALS or not isinstance(categories, dict) or categories.keys() != _TOTALS.keys():
        return {}
    rates = {name: passed[name] / count for name, count in totals.items()}
    for name, summary in categories.items():
        if (not isinstance(summary, dict) or type(summary.get("passed")) is not int
                or type(summary.get("total")) is not int or type(summary.get("rate")) is not float
                or summary["passed"] != passed[name] or summary["total"] != totals[name]
                or summary["rate"] != rates[name]):
            return {}
    return rates


def benchmark_scores(profiles: list[ModelProfile]) -> dict[str, dict[str, float]]:
    """Missing, modified, or incomparable reports provide no ranking evidence."""
    location = os.getenv("MEDHA_INTELLIGENCE_BENCHMARKS")
    if not location:
        return {}
    try:
        manifest = Path(location).resolve()
        config = _load(manifest, 128_000)
        fingerprint, pins = config.get("benchmark_sha256"), config.get("profiles")
        if (not isinstance(fingerprint, str) or not _SHA256.fullmatch(fingerprint)
                or not isinstance(pins, dict) or len(pins) > 100):
            return {}
    except (OSError, ValueError, RuntimeError):
        return {}

    scores = {}
    for profile in profiles:
        digest = pins.get(profile.id)
        if (profile.provider != "openai_compat" or not isinstance(digest, str) or not _SHA256.fullmatch(digest)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", profile.id)):
            continue
        try:
            path = (manifest.parent / profile.id / "metrics.json").resolve()
            if path.is_relative_to(manifest.parent):
                report = _load(path, 1_000_000, digest)
                if measured := _scores(report, profile.model, fingerprint):
                    scores[profile.id] = measured
        except (OSError, ValueError, RuntimeError):
            continue
    return scores
