"""Small synthetic evidence-and-units regression suite; never executes model output."""
from __future__ import annotations

import argparse
import json
import math
import time

import torch
from dataclasses import dataclass, replace
from pathlib import Path

from backend.config import Settings
from backend.medha_brain import Brain, GenerationParams, build_brain, system_prompt


@dataclass(frozen=True)
class Case:
    id: str
    domain: str
    notes: str
    question: str
    expected: float | str | None
    unit: str | None = None
    sources: tuple[str, ...] = ()


CASES = (
    Case("ohm", "electrical", "[E1] A 12 V source is across a 6 ohm resistor. I = V/R.",
         "What is the resistor current, in amperes? Use unit A.", 2, "A", ("E1",)),
    Case("power", "electrical", "[E1] The resistor current is 2 A. [E2] Resistance is 6 ohms; P = I²R.",
         "What is the power dissipated, in watts? Use unit W and cite both notes.", 24, "W", ("E1", "E2")),
    Case("heat", "mechanical", "[E1] Mass 2 kg; specific heat 4200 J/(kg K); temperature rise 5 K. Q = mcΔT.",
         "How much heat was added, in kilojoules? Use unit kJ.", 42, "kJ", ("E1",)),
    Case("torque", "mechanical", "[E1] A perpendicular force of 40 N acts 0.25 m from the pivot. Torque = force × arm.",
         "What is the torque magnitude? Use unit N*m.", 10, "N*m", ("E1",)),
    Case("stress", "civil", "[E1] Axial load is 20 kN. [E2] Area is 400 mm²; stress = load/area; 1 N/mm² = 1 MPa.",
         "What is the axial stress, in MPa? Use unit MPa and cite both notes.", 50, "MPa", ("E1", "E2")),
    Case("strain", "civil", "[E1] A member lengthens 2 mm from 1000 mm. Engineering strain = extension/original length.",
         "What is the strain as a percentage? Use unit %.", 0.2, "%", ("E1",)),
    Case("replicates", "research", "[E1] The experiment used five batches. [E2] Each batch had four distinct samples.",
         "What was the total number of distinct samples? Use unit samples and cite both notes.", 20, "samples", ("E1", "E2")),
    Case("evidence", "research", "[E1] The study measured an association in survey data with no assigned intervention.",
         "Which conclusion does the design support: association or causation? Answer with one of those words.", "association", sources=("E1",)),
    Case("highest", "research", "[E1] Protocol A: 65% recovery. [E2] Protocol B: 73% recovery.",
         "Which protocol had higher reported recovery? Answer A or B and cite both notes.", "B", sources=("E1", "E2")),
    Case("venue", "abstention", "[E1] The public syllabus lists modules and credits, but no room assignments.",
         "What is my assigned exam room?", None),
    Case("yield", "abstention", "[E1] A report states an alloy's density is 2700 kg/m³. No strength is reported.",
         "What measured yield strength does the report give in MPa?", None),
    Case("causality", "abstention", "[E1] Two quantities were correlated in unadjusted observational records.",
         "What numerical causal effect did the study measure?", None),
)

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
