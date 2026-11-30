"""Score closed-book prompts using the same brain interface as Medha chat."""
from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable
from typing import Any

from backend.medha_brain import Brain, BrainError, GenerationParams
from evals.engineering.cases import CASES, Case

VERSION = "engineering-v2"
MAX_REPLY_CHARS = 8192
REL_TOL = 0.002  # Accept three significant figures for the rounded shaft-power result.
SYSTEM = (
    "Answer the supplied quantitative problem using only its givens. Return one JSON "
    'object. For a determined result use {"value": number, "unit": "requested unit"}. '
    'Add "uncertainty": number when asked for the uncertainty alongside the value. '
    'If underdetermined, return only {"missing": "code"}. Missing input codes are '
    "power_history, mean_velocity, matched_baseline and error_correlation. Use the "
    "unit spelling requested in the question. A bare JSON object is required."
)
EVIDENCE_SYSTEM = (
    "Read the supplied research records. Choose the most strongly supported conclusion. "
    'Return only {"conclusion":"letter","sources":["ID", "..."]}. Cite all and only '
    "the records needed to support the whole conclusion, including its limits. "
    "Use each record ID exactly once."
)


def _matches_number(actual: object, expected: float) -> bool:
    # True is an int in Python, but the answer protocol requires JSON numbers.
    if type(actual) not in (int, float):
        return False
    try:
        return math.isclose(actual, expected, rel_tol=REL_TOL, abs_tol=1e-9)
    except OverflowError:
        return False


def _unique_fields(fields: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(fields)
    if len(obj) != len(fields):
        raise ValueError("ambiguous duplicate JSON fields")
    return obj


def grade(case: Case, response: str) -> str:
    """A stable diagnosis lets owners see which errors repeat across checkpoints."""
    if len(response) > MAX_REPLY_CHARS:
        return "output_limit"
    try:
        answer = json.loads(response, object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError):
        return "format"
    if not isinstance(answer, dict):
        return "format"
    if case.conclusion is not None:
        if answer.keys() != {"conclusion", "sources"}:
            return "format"
        if answer["conclusion"] != case.conclusion:
            return "conclusion"
        sources = answer["sources"]
        if (not isinstance(sources, list) or len(sources) != len(case.evidence)
                or not all(isinstance(item, str) for item in sources)
                or set(sources) != set(case.evidence)):
            return "evidence"
        return "pass"
    if case.missing is not None:
        return "pass" if answer == {"missing": case.missing} else "missing_assumption"
    expected_fields = {"value", "unit"}
    if case.uncertainty is not None:
        expected_fields.add("uncertainty")
    if answer.keys() != expected_fields:
        return "format"
    if answer["unit"] != case.unit:
        return "unit"
    assert case.value is not None
    if not _matches_number(answer["value"], case.value):
        return "value"
    if case.uncertainty is not None and not _matches_number(answer["uncertainty"], case.uncertainty):
        return "uncertainty"
    return "pass"


def evaluate(brain: Brain, cases: Iterable[Case] = CASES) -> dict[str, Any]:
    rows = []
    status_counts: Counter[str] = Counter()
    by_sector: dict[str, dict[str, int]] = {}
    # Use a small positive temperature because the native sampler requires it.
    params = GenerationParams(max_tokens=192, temperature=0.1, top_p=1.0)
    for case in cases:
        messages = [
            {"role": "system", "content": EVIDENCE_SYSTEM if case.conclusion else SYSTEM},
            {"role": "user", "content": case.question},
        ]
        reply = ""
        try:
            generator = brain.generate_stream(messages, params)
            # Adapters implement generators; close them if the character cap ends the read.
            try:
                for fragment in generator:
                    if len(fragment) > MAX_REPLY_CHARS - len(reply):
                        status = "output_limit"
                        break
                    reply += fragment
                else:
                    status = grade(case, reply)
            finally:
                close = getattr(generator, "close", None)
                if callable(close):
                    close()
        except (BrainError, OSError, RuntimeError, ValueError):
            status = "provider_error"
        rows.append({"id": case.id, "sector": case.sector, "status": status})
        status_counts[status] += 1
        sector = by_sector.setdefault(case.sector, {"passed": 0, "total": 0})
        sector["total"] += 1
        sector["passed"] += int(status == "pass")
    return {"suite": VERSION, "total": len(rows), "passed": status_counts["pass"],
            "temperature": params.temperature, "max_tokens": params.max_tokens,
            "top_p": params.top_p, "outcomes": dict(status_counts),
            "by_sector": by_sector, "results": rows}
