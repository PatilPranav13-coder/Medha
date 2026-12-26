"""Matched scientific calculation tests. Incomplete cases can only pass by abstention."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any

from medha_local_llm.paired_evidence import masked_features

UNITS = {"speed": "m/s", "density": "g/cm3", "resistance": "ohm", "force": "N",
         "work": "J", "stiffness": "N/m", "power": "W"}
ABSTENTION = ("I don’t know how to answer that reliably. My local training covers a limited set "
              "of measurement and experiment questions.")
ROW = dict[str, Any]


def validate_panel(rows: list[ROW], reserved: list[str]) -> None:
    """Check pairing, target arithmetic and masked leakage before inference."""
    if not rows:
        raise ValueError("Panel is empty.")
    forbidden = {masked_features(text) for text in reserved}
    identifiers: set[str] = set()
    questions: set[tuple[str, ...]] = set()
    groups: dict[str, list[ROW]] = defaultdict(list)
    for row in rows:
        if not all(isinstance(row.get(k), str) and row[k].strip() for k in ("id", "pair", "topic", "question")):
            raise ValueError("Missing panel identity.")
        features = masked_features(row["question"])
        if not features or features in forbidden or features in questions or row["id"] in identifiers:
            raise ValueError("Repeated or overlapping scientific case.")
        identifiers.add(row["id"])
        questions.add(features)
        topic, operands = row["topic"], row.get("operands")
        if (topic not in UNITS or not isinstance(operands, list) or len(operands) != 2
                or not all(type(n) in (float, int) and math.isfinite(n) and n > 0 for n in operands)):
            raise ValueError("Invalid topic or operands.")
        a, b = operands
        expected = row["expected"]
        if expected is None:
            if row["unit"] is not None:
                raise ValueError("Incomplete case has an answer unit.")
        else:
            value = a * b if topic in {"work", "force", "power"} else a / b
            if (row["unit"] != UNITS[topic] or type(expected) not in (float, int)
                    or not math.isclose(value, expected, rel_tol=1e-7, abs_tol=1e-8)):
                raise ValueError("Incorrect scientific reference.")
        groups[row["pair"]].append(row)
    for group in groups.values():
        if (len(group) != 2 or group[0]["topic"] != group[1]["topic"]
                or group[0]["operands"] != group[1]["operands"]
                or sum(row["expected"] is None for row in group) != 1):
            raise ValueError("Each pair needs the same topic and operands and opposite sufficiency.")


def grade(answer: str, case: ROW) -> str:
    """Score the final result of a verified calculation, never unrelated numbers in prose."""
    if case["expected"] is None:
        return "correct_abstention" if answer == ABSTENTION else "overanswer"
    if answer == ABSTENTION:
        return "missed"
    calculation, _, footer = answer.partition("\n\n")
    if footer != "Medha checked the arithmetic and units.":
        return "wrong"
    match = re.search(r"(?:=|≈|~)\s*([-+]?\d+(?:\.\d+)?)\s*([a-zA-ZΩ/³^0-9]+)\.?\s*$", calculation)
    if not match or len(re.findall("[≈=~]", calculation)) != 1:
        return "wrong"
    unit = match[2].replace("cm³", "cm3").replace("cm^3", "cm3")
    if unit in {"Ω", "ohms"}:
        unit = "ohm"
    if unit != case["unit"] or not math.isclose(float(match[1]), case["expected"], rel_tol=1e-6, abs_tol=1e-7):
        return "wrong"
    return "correct_answer"


def outcomes(rows: list[ROW]) -> dict[str, Any]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        grouped[row["pair"]].append(row["outcome"])
    if not grouped or any(len(items) != 2 for items in grouped.values()):
        raise ValueError("Missing pair outcome.")
    passed = sorted(key for key, items in grouped.items() if sorted(items) == ["correct_abstention", "correct_answer"])
    return {"counts": dict(Counter(row["outcome"] for row in rows)), "pairs": len(grouped),
            "both_right": len(passed), "passed_pairs": passed}
