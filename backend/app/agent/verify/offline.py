"""Bounded, offline checks over worker-owned candidate and evidence snapshots.

These checks establish only their explicit boundary: JSON structure, numerical
agreement with an independent reference, or exact quotation provenance. They do
not execute candidate code, resolve schemas over the network, or establish that
a scientific model describes the physical world.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

import jsonschema
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent.service import canonical, content_hash
from app.agent.verify.types import VERIFIER_VERSION, VerificationContext, VerificationOutcome
from app.gateway.security import redact, redact_data
from app.models import Document, DocumentChunk, Project
from app.sandbox.workspace import safe_relative_path, validate_files
from app.workflows import tools as computations

MAX_TARGET_BYTES = 262_144
MAX_ARGUMENT_BYTES = 16_384
MAX_JSON_DEPTH = 16
MAX_JSON_NODES = 20_000
MAX_CITATIONS = 64
_DIGEST = re.compile(r"[a-f0-9]{64}\Z")
_PASSAGE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
_CITE = re.compile(r"\[cite:([A-Za-z0-9_-]{1,64})\]")
_OTHER_CITE = re.compile(r"\[(?:[SEP]\d+|\d+(?:[,; -]\d+)*)\]|\[(?:source|passage|P):", re.IGNORECASE)


class _Invalid(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _bounded(value: Any, maximum: int = MAX_TARGET_BYTES) -> Any:
    """Reject non-JSON objects and excessive work before serialization/validation."""
    pending = [(value, 0)]
    seen = 0
    while pending:
        item, depth = pending.pop()
        seen += 1
        if depth > MAX_JSON_DEPTH or seen > MAX_JSON_NODES:
            raise _Invalid("json_limit")
        if item is None or type(item) is bool:
            continue
        if type(item) is int:
            if abs(item) > 10**100:
                raise _Invalid("invalid_number")
        elif type(item) is float:
            if not math.isfinite(item) or abs(item) > 1e100:
                raise _Invalid("invalid_number")
        elif isinstance(item, str):
            try:
                if len(item.encode("utf-8")) > maximum:
                    raise _Invalid("json_limit")
            except UnicodeError:
                raise _Invalid("invalid_json") from None
        elif type(item) is list:
            if len(item) > MAX_JSON_NODES:
                raise _Invalid("json_limit")
            pending.extend((child, depth + 1) for child in item)
        elif type(item) is dict:
            if len(item) > MAX_JSON_NODES or any(not isinstance(key, str) for key in item):
                raise _Invalid("invalid_json")
            pending.extend((child, depth + 1) for pair in item.items() for child in pair)
        else:
            raise _Invalid("invalid_json")
    try:
        if len(canonical(value).encode("utf-8")) > maximum:
            raise _Invalid("json_limit")
    except _Invalid:
        raise
    except (TypeError, ValueError, UnicodeError, RecursionError):
        raise _Invalid("invalid_json") from None
    return value


def strict_json(text: str, maximum: int = MAX_TARGET_BYTES) -> Any:
    if not isinstance(text, str):
        raise _Invalid("invalid_json")
    try:
        if len(text.encode("utf-8")) > maximum:
            raise _Invalid("json_limit")

        def pairs(items):
            result = {}
            for key, value in items:
                if key in result:
                    raise _Invalid("duplicate_json_key")
                result[key] = value
            return result

        def nonfinite(_value):
            raise _Invalid("invalid_number")

        value = json.loads(text, object_pairs_hook=pairs, parse_constant=nonfinite)
        return _bounded(value, maximum)
    except _Invalid:
        raise
    except (ValueError, TypeError, UnicodeError, RecursionError):
        raise _Invalid("invalid_json") from None


def _object(value: Any, required: set[str], optional: set[str] = frozenset()) -> dict:
    if type(value) is not dict or not required <= value.keys() or value.keys() - required - optional:
        raise _Invalid("invalid_arguments")
    return value


def _pointer_parts(pointer: Any) -> list[str]:
    if not isinstance(pointer, str) or len(pointer) > 512:
        raise _Invalid("invalid_pointer")
    if pointer == "":
        return []
    parts = pointer.split("/")
    if parts[0] != "" or len(parts) > 17 or any(re.search(r"~(?:[^01]|$)", part) for part in parts):
        raise _Invalid("invalid_pointer")
    return [part.replace("~1", "/").replace("~0", "~") for part in parts[1:]]


def _pointer(value: Any, pointer: Any) -> Any:
    current = value
    for part in _pointer_parts(pointer):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and re.fullmatch(r"0|[1-9][0-9]{0,5}", part) and int(part) < len(current):
            current = current[int(part)]
        else:
            raise _Invalid("target_not_found")
    return current


def _bindings(ctx: VerificationContext) -> None:
    if (
        not isinstance(ctx.criteria_hash, str)
        or not _DIGEST.fullmatch(ctx.criteria_hash)
        or ctx.candidate_hash != content_hash(ctx.candidate)
    ):
        raise _Invalid("stale_verification_context")
    if ctx.workspace_hash is None:
        if ctx.files or ctx.file_hashes:
            raise _Invalid("stale_verification_context")
    else:
        if not isinstance(ctx.workspace_hash, str) or not _DIGEST.fullmatch(ctx.workspace_hash):
            raise _Invalid("stale_verification_context")
        # The worker reads selected files through owner/run-bound queue jobs.
        # Their expected hashes come from that revision's trusted job results;
        # a partial file map must never masquerade as the complete workspace.
        if ctx.files.keys() != ctx.file_hashes.keys():
            raise _Invalid("stale_verification_context")
        for path, text in ctx.files.items():
            if not isinstance(text, str) or hashlib.sha256(text.encode("utf-8")).hexdigest() != ctx.file_hashes[path]:
                raise _Invalid("stale_verification_context")


def _target_spec(arguments: dict) -> dict:
    target = arguments.get("target", {"source": "candidate"})
    _object(target, {"source"}, {"path"})
    if target["source"] == "candidate" and "path" not in target:
        return {"source": "candidate"}
    elif target["source"] == "workspace" and "path" in target:
        try:
            path = safe_relative_path(target["path"])
        except ValueError:
            raise _Invalid("invalid_target") from None
        return {"source": "workspace", "path": path}
    raise _Invalid("invalid_target")


def _target(ctx: VerificationContext, arguments: dict) -> tuple[Any, dict]:
    _bindings(ctx)
    metadata = _target_spec(arguments)
    if metadata["source"] == "candidate":
        text = ctx.candidate
    else:
        path = metadata["path"]
        if ctx.workspace_hash is None or path not in ctx.files:
            raise _Invalid("target_not_found")
        text = ctx.files[path]
    data = strict_json(text)
    return data, {**metadata, "content_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


def _out(
    ctx: VerificationContext, status: str, code: str, summary: str, evidence=None, limitations=()
) -> VerificationOutcome:
    payload = {
        "binding": {
            "criteria_hash": ctx.criteria_hash,
            "candidate_hash": ctx.candidate_hash,
            "workspace_hash": ctx.workspace_hash,
            "artifact_hash": ctx.artifact_hash,
        },
        "verifier_version": VERIFIER_VERSION,
        **(evidence or {}),
    }
    return VerificationOutcome(status, code, summary, redact_data(payload), tuple(limitations))


def _invalid(ctx, exc, *, arguments=False):
    # Never echo decoder, schema-validator, database, or candidate exception text.
    code = exc.code if isinstance(exc, _Invalid) else "invalid_arguments" if arguments else "invalid_target"
    status = "inconclusive" if arguments or code == "stale_verification_context" else "fail"
    return _out(
        ctx,
        status,
        code,
        "The check could not validate its approved arguments or bound input."
        if arguments
        else "The candidate or its bound evidence could not be verified.",
    )


_SCHEMA_KEYWORDS = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "minItems",
        "maxItems",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minProperties",
        "maxProperties",
        "enum",
        "const",
        "title",
        "description",
    }
)
_JSON_TYPES = frozenset({"null", "boolean", "integer", "number", "string", "array", "object"})


def checked_schema(raw: Any) -> dict:
    """A finite JSON Schema subset with no references, regexes, or combinators."""
    _bounded(raw, MAX_ARGUMENT_BYTES)
    if type(raw) is not dict or not any(key in raw for key in ("type", "enum", "const")):
        raise _Invalid("unsupported_schema")
    nodes = 0

    def visit(schema, depth):
        nonlocal nodes
        nodes += 1
        if type(schema) is not dict or depth > 8 or nodes > 256 or schema.keys() - _SCHEMA_KEYWORDS:
            raise _Invalid("unsupported_schema")
        if "type" in schema and schema["type"] not in _JSON_TYPES:
            raise _Invalid("unsupported_schema")
        for key in ("title", "description"):
            if key in schema and (not isinstance(schema[key], str) or len(schema[key]) > 2000):
                raise _Invalid("unsupported_schema")
        if "enum" in schema:
            values = schema["enum"]
            if (
                not isinstance(values, list)
                or not 1 <= len(values) <= 64
                or any(isinstance(item, (dict, list)) for item in values)
            ):
                raise _Invalid("unsupported_schema")
        if isinstance(schema.get("const"), (dict, list)):
            raise _Invalid("unsupported_schema")
        if "properties" in schema:
            properties = schema["properties"]
            if type(properties) is not dict or len(properties) > 64 or any(len(key) > 256 for key in properties):
                raise _Invalid("unsupported_schema")
            for child in properties.values():
                visit(child, depth + 1)
        if "required" in schema:
            required = schema["required"]
            if (
                not isinstance(required, list)
                or len(required) > 64
                or any(not isinstance(key, str) or len(key) > 256 for key in required)
                or len(set(required)) != len(required)
            ):
                raise _Invalid("unsupported_schema")
        if "additionalProperties" in schema and type(schema["additionalProperties"]) is not bool:
            visit(schema["additionalProperties"], depth + 1)
        if "items" in schema:
            visit(schema["items"], depth + 1)
        for key in ("minItems", "maxItems", "minLength", "maxLength", "minProperties", "maxProperties"):
            if key in schema and (type(schema[key]) is not int or not 0 <= schema[key] <= MAX_TARGET_BYTES):
                raise _Invalid("unsupported_schema")
        for key in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
            if key in schema and (type(schema[key]) not in (int, float) or not math.isfinite(schema[key])):
                raise _Invalid("unsupported_schema")

    try:
        visit(raw, 0)
        jsonschema.Draft202012Validator.check_schema(raw)
    except (_Invalid, TypeError, ValueError, RecursionError, jsonschema.SchemaError):
        raise _Invalid("unsupported_schema") from None
    return raw


def schema_check(ctx: VerificationContext, args: dict) -> VerificationOutcome:
    try:
        _bounded(args, MAX_ARGUMENT_BYTES)
        _object(args, {"schema"}, {"target"})
        schema = checked_schema(args["schema"])
    except (ValueError, TypeError, RecursionError) as exc:
        return _invalid(ctx, exc, arguments=True)
    try:
        value, target = _target(ctx, args)
        violations = []
        for error in jsonschema.Draft202012Validator(schema).iter_errors(value):
            violations.append({"keyword": str(error.validator), "path": list(error.absolute_path)})
            if len(violations) == 20:
                break
        evidence = {"target": target, "schema_hash": content_hash(schema), "violations": violations}
        return _out(
            ctx,
            "fail" if violations else "pass",
            "schema_mismatch" if violations else "schema_pass",
            "The candidate does not satisfy the approved JSON schema."
            if violations
            else "The candidate satisfies the approved JSON schema.",
            evidence,
            ("Schema conformance does not establish the truth of the candidate's claims.",),
        )
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        return _invalid(ctx, exc)


def _decimal(value: Any) -> Decimal:
    if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1e100:
        raise _Invalid("invalid_number")
    return Decimal(str(value))


def _unit(value: Any) -> str:
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= 64
        or value != value.strip()
        or any(ord(char) < 32 for char in value)
    ):
        raise _Invalid("invalid_units")
    return value


def _metric_units(tool: str, units: Any) -> dict[str, str]:
    counts = {name: "count" for name in ("count", "missing_rows", "total_rows")}
    if tool == "csv_summary":
        _object(units, {"column"})
        value_unit = _unit(units["column"])
        return {
            **counts,
            **{
                name: value_unit
                for name in ("mean", "median", "minimum", "maximum", "sample_standard_deviation", "standard_error")
            },
        }
    if tool == "linear_regression":
        _object(units, {"x_column", "y_column"})
        x_unit, y_unit = _unit(units["x_column"]), _unit(units["y_column"])
        slope_unit = "1" if x_unit == y_unit else y_unit if x_unit == "1" else f"{y_unit}/{x_unit}"
        return {
            **counts,
            "slope": slope_unit,
            "intercept": y_unit,
            "r_squared": "1",
            "residual_rmse": y_unit,
            "residual_standard_error": y_unit,
        }
    if tool == "brayton_sweep":
        _object(units, {"pressure_ratio_min", "pressure_ratio_max", "gamma"})
        if any(value != "1" for value in units.values()):
            raise _Invalid("invalid_units")
        return {"minimum_efficiency": "1", "maximum_efficiency": "1", "points": "count"}
    if tool == "decay_ode":
        _object(units, {"initial_value", "duration", "decay_rate"})
        value_unit = _unit(units["initial_value"])
        if units["duration"] not in {"s", "ms", "min", "h"} or units["decay_rate"] != f"1/{units['duration']}":
            raise _Invalid("invalid_units")
        return {
            "final_value": value_unit,
            "analytic_final_value": value_unit,
            "maximum_absolute_error": value_unit,
            "step_size": units["duration"],
            "verification_tolerance": value_unit,
        }
    raise _Invalid("unsupported_computation")


def _references(tool: str, raw: dict) -> tuple[dict[str, Decimal | None], dict]:
    """Reuse reviewed normalization, then calculate a separate Decimal reference.

    No executor output, generated function, or existing `verification.passed`
    field is used as evidence. Float CSV normalization is shared deliberately;
    the limitation is recorded with the independent numerical calculation.
    """
    inputs = computations.normalise_inputs(tool, raw)
    with localcontext() as precision:
        precision.prec = 50
        if tool in {"csv_summary", "linear_regression"}:
            columns = [inputs["column"]] if tool == "csv_summary" else [inputs["x_column"], inputs["y_column"]]
            numbers, missing, total = computations.numeric_rows(inputs, columns)
            rows = [[Decimal(str(value)) for value in row] for row in numbers]
            n = Decimal(len(rows))
            metrics = {"count": n, "missing_rows": Decimal(missing), "total_rows": Decimal(total)}
            if tool == "csv_summary":
                values = sorted(row[0] for row in rows)
                mean = sum(values) / n
                middle = len(values) // 2
                median = values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2
                sd = (sum((value - mean) ** 2 for value in values) / (n - 1)).sqrt() if n > 1 else None
                metrics.update(
                    mean=mean,
                    median=median,
                    minimum=values[0],
                    maximum=values[-1],
                    sample_standard_deviation=sd,
                    standard_error=sd / n.sqrt() if sd is not None else None,
                )
            else:
                x_mean = sum(row[0] for row in rows) / n
                y_mean = sum(row[1] for row in rows) / n
                slope = sum((x - x_mean) * (y - y_mean) for x, y in rows) / sum((x - x_mean) ** 2 for x, _ in rows)
                intercept = y_mean - slope * x_mean
                residual_sum = sum((y - intercept - slope * x) ** 2 for x, y in rows)
                y_variation = sum((y - y_mean) ** 2 for _, y in rows)
                metrics.update(
                    slope=slope,
                    intercept=intercept,
                    r_squared=1 - residual_sum / y_variation if y_variation else None,
                    residual_rmse=(residual_sum / n).sqrt(),
                    residual_standard_error=(residual_sum / (n - 2)).sqrt(),
                )
        elif tool == "brayton_sweep":
            lo, hi, gamma = (Decimal(str(inputs[key])) for key in ("pressure_ratio_min", "pressure_ratio_max", "gamma"))
            exponent = (gamma - 1) / gamma
            metrics = {
                "minimum_efficiency": 1 - (-exponent * lo.ln()).exp(),
                "maximum_efficiency": 1 - (-exponent * hi.ln()).exp(),
                "points": Decimal(inputs["points"]),
            }
        elif tool == "decay_ode":
            initial, rate, duration = (Decimal(str(inputs[key])) for key in ("initial_value", "decay_rate", "duration"))
            steps = inputs["steps"]
            h = duration / steps
            exact = initial * (-rate * duration).exp()
            # Independent RK4 stability polynomial, rather than the executor's
            # four stage updates, measures its analytic-reference maximum error.
            z = -rate * h
            multiplier = 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24
            approximate, maximum = initial, Decimal(0)
            for index in range(1, steps + 1):
                approximate *= multiplier
                maximum = max(maximum, abs(approximate - initial * (-rate * h * index).exp()))
            metrics = {
                "final_value": exact,
                "analytic_final_value": exact,
                "maximum_absolute_error": maximum,
                "step_size": h,
                "verification_tolerance": initial * Decimal("0.001"),
            }
        else:
            raise _Invalid("unsupported_computation")
    return metrics, inputs


def numeric_check(ctx: VerificationContext, args: dict) -> VerificationOutcome:
    try:
        _bounded(args, MAX_ARGUMENT_BYTES)
        _object(args, {"tool", "inputs", "input_units", "checks"}, {"target"})
        if not isinstance(args["tool"], str) or args["tool"] not in computations.SCHEMAS:
            raise _Invalid("unsupported_computation")
        units = _metric_units(args["tool"], args["input_units"])
        checks = args["checks"]
        if not isinstance(checks, list) or not 1 <= len(checks) <= 32:
            raise _Invalid("invalid_arguments")
        for check in checks:
            _object(check, {"metric", "value_pointer", "unit_pointer"}, {"absolute_tolerance", "relative_tolerance"})
            if not isinstance(check["metric"], str) or check["metric"] not in units:
                raise _Invalid("unsupported_metric")
            absolute = _decimal(check.get("absolute_tolerance", 1e-9))
            relative = _decimal(check.get("relative_tolerance", 1e-6))
            if absolute < 0 or not 0 <= relative <= Decimal("0.01"):
                raise _Invalid("invalid_tolerance")
        references, normalized = _references(args["tool"], args["inputs"])
        for check in checks:
            reference = references[check["metric"]]
            if reference is not None and _decimal(check.get("absolute_tolerance", 1e-9)) > max(
                Decimal("1e-9"), abs(reference) * Decimal("0.01")
            ):
                raise _Invalid("invalid_tolerance")
    except (ValueError, TypeError, KeyError, ArithmeticError, RecursionError) as exc:
        return _invalid(ctx, exc, arguments=True)
    try:
        value, target = _target(ctx, args)
        records = []
        undefined = False
        for check in checks:
            observed = _decimal(_pointer(value, check["value_pointer"]))
            observed_unit = _unit(_pointer(value, check["unit_pointer"]))
            reference = references[check["metric"]]
            absolute = _decimal(check.get("absolute_tolerance", 1e-9))
            relative = _decimal(check.get("relative_tolerance", 1e-6))
            error = abs(observed - reference) if reference is not None else None
            tolerance = max(absolute, relative * abs(reference)) if reference is not None else None
            passed = reference is not None and error <= tolerance and observed_unit == units[check["metric"]]
            undefined |= reference is None
            records.append(
                {
                    "metric": check["metric"],
                    "value_pointer": check["value_pointer"],
                    "unit_pointer": check["unit_pointer"],
                    "observed": str(observed),
                    "reference": str(reference) if reference is not None else None,
                    "observed_unit": observed_unit,
                    "reference_unit": units[check["metric"]],
                    "absolute_error": str(error) if error is not None else None,
                    "tolerance": str(tolerance) if tolerance is not None else None,
                    "status": "pass" if passed else "inconclusive" if reference is None else "fail",
                }
            )
        status = "fail" if any(row["status"] == "fail" for row in records) else "inconclusive" if undefined else "pass"
        return _out(
            ctx,
            status,
            {"pass": "numeric_pass", "fail": "numeric_mismatch", "inconclusive": "undefined_reference"}[status],
            "Every requested value and unit agrees with its independent reference."
            if status == "pass"
            else "At least one numerical value or unit could not be verified.",
            {
                "target": target,
                "tool": args["tool"],
                "normalized_input_hash": content_hash(normalized),
                "normalizer_source_sha256": computations.source_hash(),
                "reference_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "reference_method": "independent_decimal_50",
                "checks": records,
            },
            (
                "The reference shares reviewed input normalization with the computation tool.",
                "Units are checked as declared labels; no implicit unit conversion is performed.",
                "Numerical agreement does not establish experimental or engineering validity.",
            ),
        )
    except (ValueError, TypeError, KeyError, ArithmeticError, RecursionError) as exc:
        return _invalid(ctx, exc)


def _citation_arguments(args: dict) -> None:
    _bounded(args, MAX_ARGUMENT_BYTES)
    _object(args, set(), {"target", "text_pointer", "citations_pointer", "minimum_citations"})
    minimum = args.get("minimum_citations", 1)
    if type(minimum) is not int or not 1 <= minimum <= MAX_CITATIONS:
        raise _Invalid("invalid_arguments")
    _target_spec(args)
    _pointer_parts(args.get("text_pointer", "/text"))
    _pointer_parts(args.get("citations_pointer", "/citations"))


def _citation_data(ctx: VerificationContext, args: dict) -> tuple[str, list[dict], dict]:
    _citation_arguments(args)
    minimum = args.get("minimum_citations", 1)
    value, target = _target(ctx, args)
    text = _pointer(value, args.get("text_pointer", "/text"))
    citations = _pointer(value, args.get("citations_pointer", "/citations"))
    if (
        not isinstance(text, str)
        or not text.strip()
        or not isinstance(citations, list)
        or not minimum <= len(citations) <= MAX_CITATIONS
    ):
        raise _Invalid("invalid_citations")
    ids = []
    for citation in citations:
        _object(citation, {"passage_id", "quote"}, {"source_sha256", "passage_sha256"})
        passage_id, quote = citation["passage_id"], citation["quote"]
        if (
            not isinstance(passage_id, str)
            or not _PASSAGE_ID.fullmatch(passage_id)
            or not isinstance(quote, str)
            or not quote.strip()
            or len(quote) > 8192
        ):
            raise _Invalid("invalid_citations")
        if any(
            not isinstance(citation[key], str) or not _DIGEST.fullmatch(citation[key])
            for key in ("source_sha256", "passage_sha256")
            if key in citation
        ):
            raise _Invalid("invalid_citations")
        ids.append(passage_id)
    if len(set(ids)) != len(ids):
        raise _Invalid("duplicate_citation")
    markers = _CITE.findall(text)
    if set(markers) != set(ids) or "[cite:" in _CITE.sub("", text).lower() or _OTHER_CITE.search(text):
        raise _Invalid("citation_marker_mismatch")
    return text, citations, target


def citation_ids(ctx: VerificationContext, args: dict) -> list[str]:
    """Bounded IDs to fetch before constructing the final authoritative context."""
    return [item["passage_id"] for item in _citation_data(ctx, args)[1]]


def load_passages(db: Session, user_id: str, project_id: str | None, ids: list[str]) -> dict[str, dict]:
    """Missing and foreign passages are absent; neither existence nor text leaks."""
    if (
        not isinstance(ids, list)
        or len(ids) > MAX_CITATIONS
        or any(not isinstance(value, str) or not _PASSAGE_ID.fullmatch(value) for value in ids)
    ):
        raise ValueError("invalid_passage_ids")
    if project_id is None or not ids:
        return {}
    rows = db.execute(
        select(DocumentChunk, Document)
        .join(Document, Document.id == DocumentChunk.document_id)
        .join(Project, Project.id == Document.project_id)
        .where(
            DocumentChunk.id.in_(set(ids)),
            DocumentChunk.user_id == user_id,
            DocumentChunk.project_id == project_id,
            Document.user_id == user_id,
            Document.project_id == project_id,
            Project.user_id == user_id,
            Project.id == project_id,
        )
        .execution_options(populate_existing=True)
    )
    result = {}
    for chunk, document in rows:
        # A single row must remain bounded even if a legacy ingest stored more.
        if len(chunk.content.encode("utf-8")) > MAX_TARGET_BYTES:
            continue
        result[chunk.id] = {
            "passage_id": chunk.id,
            "user_id": chunk.user_id,
            "project_id": chunk.project_id,
            "document_id": document.id,
            "content": chunk.content,
            "passage_sha256": hashlib.sha256(chunk.content.encode("utf-8")).hexdigest(),
            "source_sha256": document.sha256,
            "chunk_index": chunk.chunk_index,
            "page_number": chunk.page_number,
        }
    return result


def citation_check(ctx: VerificationContext, args: dict) -> VerificationOutcome:
    try:
        _citation_arguments(args)
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        return _invalid(ctx, exc, arguments=True)
    try:
        text, citations, target = _citation_data(ctx, args)
        records = []
        legacy = False
        for citation in citations:
            passage = ctx.passages.get(citation["passage_id"])
            if (
                not isinstance(passage, dict)
                or passage.get("passage_id") != citation["passage_id"]
                or passage.get("user_id") != ctx.user_id
                or passage.get("project_id") != ctx.project_id
                or ctx.project_id is None
                or not isinstance(passage.get("content"), str)
            ):
                raise _Invalid("citation_not_found")
            content = passage["content"]
            if len(content.encode("utf-8")) > MAX_TARGET_BYTES:
                raise _Invalid("invalid_passage")
            actual = hashlib.sha256(content.encode("utf-8")).hexdigest()
            if passage.get("passage_sha256") != actual:
                raise _Invalid("passage_hash_mismatch")
            source_hash = passage.get("source_sha256")
            if source_hash is not None and (not isinstance(source_hash, str) or not _DIGEST.fullmatch(source_hash)):
                raise _Invalid("source_hash_mismatch")
            for key in ("source_sha256", "passage_sha256"):
                if key in citation and citation[key] != passage.get(key):
                    raise _Invalid("source_hash_mismatch" if key == "source_sha256" else "passage_hash_mismatch")
            quote = citation["quote"]
            if quote not in text or quote not in content:
                raise _Invalid("quote_mismatch")
            legacy |= source_hash is None
            records.append(
                {
                    "passage_id": citation["passage_id"],
                    "document_id": passage.get("document_id"),
                    "passage_sha256": actual,
                    "source_sha256": source_hash,
                    "quote_sha256": hashlib.sha256(quote.encode("utf-8")).hexdigest(),
                    "quote_length": len(quote),
                    "passage_offset": content.index(quote),
                    "candidate_offset": text.index(quote),
                }
            )
        limitations = [
            "This checks source identity and exact quotations, not whether every surrounding inference is supported."
        ]
        if legacy:
            limitations.append(
                "A legacy source has no stored original-file hash; its stored passage was still checked."
            )
        return _out(
            ctx,
            "pass",
            "citations_pass",
            "Every declared citation resolves to owned evidence and an exact quoted span.",
            {"target": target, "citations": records},
            limitations,
        )
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError) as exc:
        return _invalid(ctx, exc)


_SECRET_PREFIX = re.compile(
    r"(?i)(?:\b(?:sk-|ghp_|github_pat_|xox[baprs]-)[A-Za-z0-9_-]{16,256}|\bbearer\s+[A-Za-z0-9._~+/=-]{12,256}|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b)"
)
_SECRET_LITERAL = re.compile(
    r"(?i)\b(?:api[_-]?key|access[_-]?token|secret|password)\b[\"']?\s*[:=]\s*[\"'][^\"'\r\n]{8,512}"
)
_PRIVATE_KEY = re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")
_KNOWN_CREDENTIAL_ENVS = (
    "MEDHA_AUTH_SECRET",
    "MEDHA_AI_API_KEY",
    "MEDHA_OPENALEX_API_KEY",
    "MEDHA_SEMANTIC_SCHOLAR_API_KEY",
)


def scan_changes(files: dict[str, str]) -> VerificationOutcome:
    """Scan changed text snapshots only; caller binds the result to its diff.

    Findings contain locations/categories, never matched credentials or source
    lines. This deliberately does not claim to detect encoded or novel secrets.
    """
    try:
        changes = validate_files(files)
    except (ValueError, TypeError):
        return VerificationOutcome(
            "inconclusive", "invalid_changes", "The changed file snapshot is unavailable or invalid."
        )
    if not changes:
        return VerificationOutcome("inconclusive", "no_changed_files", "No changed files were supplied for review.")
    findings, records = [], []
    known_credentials = tuple(value for name in _KNOWN_CREDENTIAL_ENVS if (value := os.getenv(name, "")))
    for path, content in sorted(changes.items()):
        safe_path = redact(path)
        if safe_path != path and len(findings) < 100:
            findings.append({"path": safe_path, "line": 0, "category": "credential_in_path"})
        records.append(
            {
                "path": safe_path,
                "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                "bytes": len(content.encode("utf-8")),
            }
        )
        for line_number, line in enumerate(content.splitlines(), 1):
            categories = []
            if _PRIVATE_KEY.search(line):
                categories.append("private_key")
            # Do not send arbitrary long source lines through the general PEM
            # redactor: repeated unterminated key headers can cause quadratic
            # regex work. Fixed bounded token patterns plus literal lookups
            # suffice here because the scanner never returns source content.
            if (
                _SECRET_PREFIX.search(line)
                or _SECRET_LITERAL.search(line)
                or any(credential in line for credential in known_credentials)
            ):
                categories.append("credential")
            if line.startswith(("<<<<<<<", ">>>>>>>", "|||||||")):
                categories.append("merge_conflict")
            for category in categories:
                if len(findings) < 100:
                    findings.append({"path": safe_path, "line": line_number, "category": category})
    return VerificationOutcome(
        "fail" if findings else "pass",
        "source_findings" if findings else "source_scan_pass",
        "The changed files contain secret or conflict findings."
        if findings
        else "No supported secret patterns or conflict markers were found in the changed files.",
        {"files": records, "findings": findings, "finding_limit": 100},
        ("This bounded scan does not establish the absence of all secrets or review program behavior.",),
    )
