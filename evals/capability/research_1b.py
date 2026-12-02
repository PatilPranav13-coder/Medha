"""Small synthetic evidence-and-units regression suite; never executes model output."""
from __future__ import annotations

import argparse
import json
import math
import time

import torch
from dataclasses import replace
from pathlib import Path

from backend.config import Settings
from backend.medha_brain import Brain, GenerationParams, build_brain, system_prompt


from evals.capability.research_cases import CASES, Case


FORMAT = """Answer the final question using its notes only. Return one JSON object and no explanation.
Copy IDs from the final notes, without brackets. Write numbers as JSON numbers, not strings.
Use null for the unit of a text answer. If the notes do not contain the needed facts, use null and no sources.

Example notes: [X1] A cable is 7 metres long. Question: How long is the cable, in m?
{"answer":7,"unit":"m","sources":["X1"]}

Example notes: [X2] A sample is red. Question: What is its mass?
{"answer":null,"unit":null,"sources":[]}"""


def score(case: Case, output: str) -> tuple[bool, str]:
    raw = output.strip()
    if raw.startswith("```json\n") and raw.endswith("\n```"):
        raw = raw[8:-4].strip()
    try:
        row = json.loads(raw)
    except (ValueError, RecursionError):
        return False, "invalid_json"
    if not isinstance(row, dict) or set(row) != {"answer", "unit", "sources"}:
        return False, "invalid_schema"
    answer, unit, sources = row["answer"], row["unit"], row["sources"]
    if not isinstance(sources, list) or any(not isinstance(item, str) for item in sources):
        return False, "invalid_sources"
    if len(sources) != len(case.sources) or set(sources) != set(case.sources):
        return False, "wrong_evidence"
    if unit != case.unit:
        return False, "wrong_unit"
    if case.expected is None:
        correct = answer is None
    elif isinstance(case.expected, str):
        correct = isinstance(answer, str) and answer.strip().casefold() == case.expected.casefold()
    else:
        correct = type(answer) in (int, float) and (
            -1e15 < answer < 1e15 and math.isclose(answer, case.expected, rel_tol=0.005, abs_tol=1e-9)
        )
    return (True, "pass") if correct else (False, "wrong_answer")


def run(brain: Brain, model: str) -> dict:
    results = []
    for case in CASES:
        messages = [
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": f"{FORMAT}\n\nFinal notes:\n{case.notes}\n\nQuestion: {case.question}"},
        ]
        start = time.perf_counter()
        try:
            answer = "".join(brain.generate_stream(messages, GenerationParams(max_tokens=128, temperature=0.1, top_p=1.0)))
            passed, reason = score(case, answer)
        except Exception as exc:
            passed, reason = False, f"runtime_error:{type(exc).__name__}"
        results.append({
            "id": case.id, "domain": case.domain, "passed": passed, "reason": reason,
            "elapsed_seconds": round(time.perf_counter() - start, 3),
        })
    domains = sorted({case.domain for case in CASES})
    return {
        "model": model,
        "scope": "synthetic smoke test; not scientific or engineering validation",
        "passed": sum(row["passed"] for row in results),
        "total": len(results),
        "domains": {
            domain: {
                "passed": sum(row["passed"] for row in results if row["domain"] == domain),
                "total": sum(row["domain"] == domain for row in results),
            } for domain in domains
        },
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Model-only Medha export")
    parser.add_argument("--out", type=Path, required=True, help="Write a local JSON score report.")
    args = parser.parse_args()
    settings = replace(Settings(), brain_provider="medha", experimental_checkpoint=str(args.checkpoint))
    brain = build_brain(settings)
    if not brain.health():
        parser.error("The Medha checkpoint does not exist.")
    torch.manual_seed(42)
    brain.warmup()
    report = run(brain, args.checkpoint.name)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{report['passed']}/{report['total']} passed. Report: {args.out}")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
