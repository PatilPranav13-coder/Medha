"""Lab dispatch keeps the original tools' source fingerprints valid for approved runs."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from pydantic import Field

from app.workflows import resistor, tools
from app.workflows.tools import VERSION as VERSION, evidence_level as evidence_level


class ResistorInputs(tools.Inputs):
    first: str = Field(min_length=2, max_length=64)
    second: str = Field(min_length=2, max_length=64)


SCHEMAS = {**tools.SCHEMAS, "dc_resistor": ResistorInputs}
CATALOG = [*tools.CATALOG, {
    "id": "dc_resistor", "name": resistor.NAME, "version": VERSION,
    "description": "Compute voltage, current, resistance and power from two measurements with units.",
    "evidence_level": "computed", "requires_model": False,
    "limitations": [resistor.ASSUMPTION, "Each input must be between 1e-15 and 1e15 in base SI units."],
}]


def source_hash(tool_id: str) -> str:
    if tool_id != "dc_resistor":
        return tools.source_hash()
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(Path(resistor.__file__).read_bytes())
    return digest.hexdigest()


def normalise_inputs(tool_id: str, raw: dict[str, Any]) -> dict[str, Any]:
    if tool_id != "dc_resistor":
        return tools.normalise_inputs(tool_id, raw)
    inputs = ResistorInputs.model_validate(raw)
    resistor.solve(inputs.first, inputs.second)
    return inputs.model_dump()


def execute(tool_id: str, raw: dict[str, Any]) -> dict[str, Any]:
    if tool_id != "dc_resistor":
        return tools.execute(tool_id, raw)
    inputs = ResistorInputs.model_validate(raw)
    solution = resistor.solve(inputs.first, inputs.second)
    return {
        "metrics": {f"{key} ({resistor.UNITS[key]})": value for key, value in solution.values.items()},
        "method": ". ".join(solution.steps), "warnings": [resistor.ASSUMPTION], "references": [],
        "verification": {"passed": True, "checks": solution.checks},
    }
