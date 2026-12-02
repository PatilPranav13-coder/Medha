"""Fingerprint-only interface between the evaluation bank and pool admission."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from hashlib import sha256

from .pool_sources import canonical, digest

THRESHOLD = 0.82


@dataclass(frozen=True)
class Print:
    exact: str
    shingles: frozenset[bytes]


def fingerprint(text: str) -> Print:
    words = re.findall(r"\w+|[^\w\s]", unicodedata.normalize("NFKC", text).casefold())
    # Collapse numeric variants for approximate matching. Keep exact hashing distinct.
    normalized = ["<number>" if word.isdecimal() else word for word in words]
    windows = (normalized[i : i + 5] for i in range(max(0, len(words) - 4)))
    shingles = frozenset(sha256(" ".join(window).encode()).digest() for window in windows)
    return Print(digest(canonical(words)), shingles)


def match(a: Print, b: Print) -> str | None:
    if a.exact == b.exact:
        return "exact"
    if not a.shingles or not b.shingles:
        return None
    intersection = len(a.shingles & b.shingles)
    if intersection / len(a.shingles | b.shingles) >= THRESHOLD:
        return "near"
    return None


def protected() -> tuple[list[Print], dict]:
    from evals.capability.bank import load_tasks

    from dataclasses import asdict
    from evals.capability.research_cases import CASES

    tasks = load_tasks()
    fingerprints = []

    def walk(value):
        if isinstance(value, str) and len(value.split()) >= 4:
            fingerprints.append(fingerprint(value))
        elif isinstance(value, dict):
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    for task in tasks:
        for key in (
            "prompt",
            "turns",
            "expected",
            "tests",
            "setup",
            "checks",
            "expected_rows",
            "constraints",
            "rules",
            "forbidden",
            "pattern",
        ):
            if key in task:
                walk(task[key])
        for key in ("tests", "expected_rows", "checks", "rules"):
            if key in task:
                fingerprints.append(fingerprint(canonical(task[key]).decode()))
    cases = [asdict(case) for case in CASES]
    for case in cases:
        walk(case["notes"])
        walk(case["question"])
        fingerprints.append(fingerprint(canonical(case).decode()))
    return fingerprints, dict(
        collection="evals.capability.bank.load_tasks",
        tasks=len(tasks),
        research_collection="evals.capability.research_cases.CASES",
        research_tasks=len(cases),
        research_sha256=digest(canonical(cases)),
        sha256=digest(canonical(tasks)),
        reference_fields=len(fingerprints),
        method="casefolded exact tokens and numeric-normalized five-token Jaccard",
        threshold=THRESHOLD,
    )


def decisions(items: list[dict], bank: list[Print]) -> dict[str, str]:
    """Compare all stages together. Held-out partitions own overlapping content."""
    blocked = {}
    sealed = []
    groups = {}
    seen = []
    for row in sorted(items, key=lambda r: ({"test": 0, "validation": 1, "train": 2}[r["split"]], r["record_id"])):
        key = row["record_id"]
        if row["split"] != groups.setdefault(row["family"], row["split"]):
            blocked[key] = "family_split_conflict"
            continue
        prompt = fingerprint(row.get("prompt", row.get("text", "")))
        fields = [prompt]
        for name in ("answer", "rejected"):
            if row.get(name) and len(row[name].split()) >= 4:
                fields.append(fingerprint(row[name]))
        for name in ("base", "fixed", "tests", "passage"):
            text = row.get("parameters", {}).get(name)
            if isinstance(text, str) and text:
                fields.append(fingerprint(text))
        if any(match(p, q) for p in fields for q in bank):
            blocked[key] = "protected_evaluation"
            continue
        if any(match(p, q) for p in fields for q in sealed):
            blocked[key] = "sealed_evaluation_overlap"
            continue
        for previous in seen:
            kind = match(prompt, previous)
            if kind:
                blocked[key] = kind + "_duplicate"
                break
        else:
            seen.append(prompt)
        if row["split"] == "test":
            sealed.extend(fields)
    return blocked
