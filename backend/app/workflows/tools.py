"""Reviewed deterministic tools. No eval, shell, model, or generated code runs here.

All inputs are validated and bounded before a run is reviewed. A future arbitrary
Python worker must be isolated separately; this registry is not a sandbox.
"""
from __future__ import annotations

import csv
import hashlib
import io
import math
import statistics
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from research_lab import engine as lab

VERSION = "1.0.0"
MAX_ROWS = 10_000


class Inputs(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class CsvSummary(Inputs):
    csv_text: str = Field(min_length=1, max_length=150_000)
    column: str = Field(min_length=1, max_length=80)


class Regression(Inputs):
    csv_text: str = Field(min_length=1, max_length=150_000)
    x_column: str = Field(min_length=1, max_length=80)
    y_column: str = Field(min_length=1, max_length=80)


class BraytonSweep(Inputs):
    pressure_ratio_min: float = Field(default=2, ge=1, le=100)
    pressure_ratio_max: float = Field(default=20, ge=1, le=100)
    gamma: float = Field(default=1.4, gt=1, le=2)
    points: int = Field(default=20, ge=2, le=200, strict=True)


class Decay(Inputs):
    initial_value: float = Field(default=1, gt=0, le=1e9)
    decay_rate: float = Field(default=0.5, gt=0, le=100)
    duration: float = Field(default=10, gt=0, le=1e4)
    steps: int = Field(default=100, ge=4, le=2000, strict=True)


class FormulaSweep(Inputs):
    spec_json: str = Field(min_length=2, max_length=lab.MAX_SPEC_BYTES,
                           description="JSON with parameters, formulas and checks. Up to 64 numerical cases.")


SCHEMAS = {
    "csv_summary": CsvSummary,
    "linear_regression": Regression,
    "brayton_sweep": BraytonSweep,
    "decay_ode": Decay,
    "formula_sweep": FormulaSweep,
}

CATALOG = [
    {
        "id": "formula_sweep", "name": "Numerical experiment sandbox", "version": VERSION,
        "description": "Sweep parameter combinations, compute scalar equations and evaluate test assertions.",
        "evidence_level": "computed", "requires_model": False,
        "limitations": ["Computed values depend on the supplied equations, units and inputs.",
                        "Passing these checks does not establish agreement with experimental observations."],
    },
    {
        "id": "csv_summary", "name": "CSV descriptive statistics", "version": VERSION,
        "description": "Summarise one numeric column and estimate a mean confidence interval for n ≥ 30.",
        "evidence_level": "computed", "requires_model": False,
        "limitations": ["The 95% interval uses a normal approximation and assumes independent observations.",
                        "No interval is reported below 30 observations; missing entries are counted."],
    },
    {
        "id": "linear_regression", "name": "Ordinary least squares", "version": VERSION,
        "description": "Fit y = intercept + slope × x, reporting fit and residual diagnostics.",
        "evidence_level": "computed", "requires_model": False,
        "limitations": ["Association does not establish causation; no extrapolation is validated.",
                        "Rows missing either selected value are excluded and counted."],
    },
    {
        "id": "brayton_sweep", "name": "Ideal Brayton cycle sweep", "version": VERSION,
        "description": "Compare ideal thermal efficiency across compressor pressure ratios.",
        "evidence_level": "simulated", "requires_model": False,
        "limitations": ["Ideal constant-gamma gas, isentropic compressor and turbine, no pressure losses.",
                        "Not a jet-engine design, thrust estimate, or manufacturing validation."],
        "references": [
            {"title": "MIT Unified Engineering: Brayton cycle efficiency", "url": "https://web.mit.edu/16.unified/www/SPRING/propulsion/notes/node27.html"},
            {"title": "NASA Glenn: Brayton cycle", "url": "https://www.grc.nasa.gov/www/k-12/airplane/brayton.html"},
        ],
    },
    {
        "id": "decay_ode", "name": "ODE with analytic verification", "version": VERSION,
        "description": "Integrate dy/dt = −k y with RK4 and compare every step with y₀ exp(−kt).",
        "evidence_level": "simulated", "requires_model": False,
        "limitations": ["A reference numerical experiment for a first-order decay model.",
                        "The timestep is bounded for stability; it does not validate a physical system."],
    },
]


def source_hash() -> str:
    # Freeze the evaluator version as well as the wrapper used by a reviewed run.
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(Path(lab.__file__).read_bytes())
    return digest.hexdigest()


def parse_csv(text: str) -> tuple[list[str], list[list[str]]]:
    if "\x00" in text:
        raise ValueError("CSV cannot contain null bytes.")
    try:
        reader = csv.reader(io.StringIO(text.lstrip("\ufeff")), strict=True)
        headers = [value.strip() for value in next(reader)]
        if not 1 <= len(headers) <= 32 or any(not value or len(value) > 80 for value in headers):
            raise ValueError("CSV must have 1–32 named columns, each at most 80 characters.")
        if len(set(headers)) != len(headers):
            raise ValueError("CSV column names must be unique.")
        rows = []
        for row in reader:
            if not row or all(not value.strip() for value in row):
                continue
            if len(row) != len(headers):
                raise ValueError("Every CSV row must match the header column count.")
            rows.append(row)
            if len(rows) > MAX_ROWS:
                raise ValueError("CSV is limited to 10,000 data rows.")
        if not rows:
            raise ValueError("CSV must contain data rows.")
        return headers, rows
    except (csv.Error, StopIteration) as exc:
        raise ValueError("CSV is empty or malformed.") from exc


def numeric_rows(inputs: dict[str, Any], columns: list[str]) -> tuple[list[list[float]], int, int]:
    headers, rows = parse_csv(inputs["csv_text"])
    if any(column not in headers for column in columns):
        raise ValueError("A selected numeric column was not found in the CSV header.")
    indexes = [headers.index(column) for column in columns]
    values, missing = [], 0
    for row in rows:
        cells = [row[index].strip() for index in indexes]
        if any(not value for value in cells):
            missing += 1
            continue
        try:
            numbers = [float(value) for value in cells]
        except ValueError as exc:
            raise ValueError("Selected columns must contain numeric values or empty cells.") from exc
        if any(not math.isfinite(value) or abs(value) > 1e12 for value in numbers):
            raise ValueError("Numeric values must be finite and no larger than 1e12 in magnitude.")
        values.append(numbers)
    if not values:
        raise ValueError("No complete numeric observations were found.")
    return values, missing, len(rows)


def normalise_inputs(tool_id: str, raw: dict[str, Any]) -> dict[str, Any]:
    schema = SCHEMAS.get(tool_id)
    if schema is None:
        raise ValueError("Choose a tool from the registered tool catalogue.")
    inputs = schema.model_validate(raw).model_dump()
    if tool_id == "formula_sweep":
        spec = lab.decode_spec(inputs["spec_json"].encode("utf-8"))
        lab.prepare_experiment(spec)
    elif tool_id == "csv_summary":
        numeric_rows(inputs, [inputs["column"]])
    elif tool_id == "linear_regression":
        if inputs["x_column"] == inputs["y_column"]:
            raise ValueError("Choose different predictor and response columns.")
        pairs, _, _ = numeric_rows(inputs, [inputs["x_column"], inputs["y_column"]])
        if len(pairs) < 3 or len({pair[0] for pair in pairs}) < 2:
            raise ValueError("Regression needs at least 3 complete rows and 2 distinct predictor values.")
        x_mean = statistics.mean(pair[0] for pair in pairs)
        if math.fsum((pair[0] - x_mean) ** 2 for pair in pairs) == 0:
            raise ValueError("Predictor variation is too small for floating-point regression. Rescale its units.")
    elif tool_id == "brayton_sweep" and inputs["pressure_ratio_max"] <= inputs["pressure_ratio_min"]:
        raise ValueError("Maximum pressure ratio must exceed the minimum.")
    elif tool_id == "decay_ode" and inputs["decay_rate"] * inputs["duration"] / inputs["steps"] > 0.5:
        raise ValueError("Increase steps or reduce duration/rate until k × duration / steps ≤ 0.5.")
    return inputs


def _summary(inputs: dict[str, Any]) -> dict[str, Any]:
    rows, missing, total = numeric_rows(inputs, [inputs["column"]])
    values = [row[0] for row in rows]
    n = len(values)
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if n > 1 else None
    se = sd / math.sqrt(n) if sd is not None else None
    interval = [mean - 1.959963984540054 * se, mean + 1.959963984540054 * se] if n >= 30 and se is not None else None
    return {
        "metrics": {"count": n, "missing_rows": missing, "total_rows": total,
                    "mean": mean, "median": statistics.median(values), "minimum": min(values),
                    "maximum": max(values), "sample_standard_deviation": sd, "standard_error": se},
        "mean_interval_95": interval,
        "method": "Sample mean, median and sample standard deviation (n−1). 95% normal-approximation mean interval for n ≥ 30.",
        "warnings": ["The mean interval assumes independent observations; data representativeness is not established."]
                    + (["Fewer than 30 observations: no normal-approximation confidence interval reported."] if n < 30 else []),
        "verification": {"passed": min(values) <= mean <= max(values), "checks": ["Mean is within observed range."]},
    }


def _regression(inputs: dict[str, Any]) -> dict[str, Any]:
    rows, missing, total = numeric_rows(inputs, [inputs["x_column"], inputs["y_column"]])
    x, y = [row[0] for row in rows], [row[1] for row in rows]
    x_mean, y_mean = statistics.mean(x), statistics.mean(y)
    xx = math.fsum((value - x_mean) ** 2 for value in x)
    xy = math.fsum((xi - x_mean) * (yi - y_mean) for xi, yi in rows)
    slope = xy / xx
    intercept = y_mean - slope * x_mean
    residuals = [yi - (intercept + slope * xi) for xi, yi in rows]
    sse = math.fsum(value * value for value in residuals)
    sst = math.fsum((value - y_mean) ** 2 for value in y)
    return {
        "metrics": {"count": len(rows), "missing_rows": missing, "total_rows": total,
                    "slope": slope, "intercept": intercept,
                    "r_squared": 1 - sse / sst if sst else None,
                    "residual_rmse": math.sqrt(sse / len(rows)),
                    "residual_standard_error": math.sqrt(sse / (len(rows) - 2))},
        "series": [{"x": xi, "y": yi, "fitted": intercept + slope * xi} for xi, yi in rows[:200]],
        "series_truncated": len(rows) > 200,
        "method": "Ordinary least squares with an intercept, calculated from centred sums.",
        "warnings": ["Inspect residuals and independence before inference. Association is not causation.",
                     "R² is undefined (null) when the response is constant."],
        "verification": {"passed": abs(statistics.mean(residuals)) <= max(1, max(map(abs, y))) * 1e-10,
                         "checks": ["Mean residual is approximately zero for a fit with an intercept."]},
    }


def _brayton(inputs: dict[str, Any]) -> dict[str, Any]:
    lo, hi, gamma, count = (inputs[key] for key in ("pressure_ratio_min", "pressure_ratio_max", "gamma", "points"))
    exponent = (gamma - 1) / gamma
    rows = [{"pressure_ratio": lo + (hi - lo) * index / (count - 1)} for index in range(count)]
    for row in rows:
        row["efficiency"] = 1 - row["pressure_ratio"] ** (-exponent)
    return {
        "metrics": {"minimum_efficiency": rows[0]["efficiency"], "maximum_efficiency": rows[-1]["efficiency"], "points": count},
        "series": rows,
        "method": "Ideal Brayton thermal efficiency η = 1 − rₚ^(−(γ−1)/γ); pressures are absolute and ratios dimensionless.",
        "warnings": ["Constant heat capacities, isentropic compression/expansion, no pressure losses.",
                     "This conceptual cycle calculation omits temperature constraints, component maps, fuel and thrust."],
        "verification": {"passed": all(0 <= row["efficiency"] < 1 for row in rows),
                         "checks": ["Every efficiency is in [0,1).", "The pressure-ratio-one reference has zero ideal efficiency."]},
    }


def _decay(inputs: dict[str, Any]) -> dict[str, Any]:
    initial, rate, duration, count = (inputs[key] for key in ("initial_value", "decay_rate", "duration", "steps"))
    h, value = duration / count, initial
    rows = [{"time": 0.0, "value": value, "reference": value, "absolute_error": 0.0}]
    max_error = 0.0
    for index in range(1, count + 1):
        k1 = -rate * value
        k2 = -rate * (value + h * k1 / 2)
        k3 = -rate * (value + h * k2 / 2)
        k4 = -rate * (value + h * k3)
        value += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        time_value = index * h
        exact = initial * math.exp(-rate * time_value)
        error = abs(value - exact)
        max_error = max(error, max_error)
        if index == count or index % max(1, math.ceil(count / 200)) == 0:
            rows.append({"time": time_value, "value": value, "reference": exact, "absolute_error": error})
    tolerance = initial * 0.001
    return {
        "metrics": {"final_value": value, "analytic_final_value": initial * math.exp(-rate * duration),
                    "maximum_absolute_error": max_error, "step_size": h, "verification_tolerance": tolerance},
        "series": rows,
        "method": "Classical fourth-order Runge–Kutta applied to dy/dt = −k y, checked against y₀ exp(−kt). Time and k must use reciprocal units.",
        "warnings": ["A mathematical reference experiment; no empirical physical validation is performed."],
        "verification": {"passed": max_error <= tolerance,
                         "checks": ["All computed steps agree with the analytic solution within 0.1% of initial value."]},
    }


def _formula_sweep(inputs: dict[str, Any]) -> dict[str, Any]:
    spec = lab.decode_spec(inputs["spec_json"].encode("utf-8"))
    result = lab.run_experiment(spec)
    return {
        "metrics": {key: result[key] for key in ("case_count", "check_count", "failure_count")},
        "method": "Evaluated each supplied assertion for every combination of parameter values.",
        "warnings": ["Check the equations and units against the physical system and independent measurements."],
        "verification": {"passed": result["passed"], "checks": [item["name"] for item in spec["checks"]]},
        "cases": result["cases"],
    }


EXECUTORS = {"csv_summary": _summary, "linear_regression": _regression,
             "brayton_sweep": _brayton, "decay_ode": _decay, "formula_sweep": _formula_sweep}


def execute(tool_id: str, inputs: dict[str, Any]) -> dict[str, Any]:
    normal = normalise_inputs(tool_id, inputs)
    result = EXECUTORS[tool_id](normal)
    result["references"] = next(item.get("references", []) for item in CATALOG if item["id"] == tool_id)
    return result


def evidence_level(tool_id: str) -> Literal["computed", "simulated"]:
    return "simulated" if tool_id in {"brayton_sweep", "decay_ode"} else "computed"
