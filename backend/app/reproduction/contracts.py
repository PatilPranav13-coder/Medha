"""Frozen, bounded paper/CSV contracts; uploaded content never becomes policy.

The small built-in test program is reviewed application code. It is staged as
data and executed only by the existing Docker sandbox, never by this module.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from decimal import Decimal

import jsonschema

from app.workflows import tools as computations

MAX_CSV_BYTES = 8192
MAX_FILE_CHARACTERS = 16_384
MAX_RESULT_BYTES = 16_384
METHODS = frozenset({"csv_summary", "linear_regression"})
TEST_COMMAND = ["python", "-m", "unittest", "discover", "-s", "tests", "-t", "tests",
                "-p", "test_reproduction.py"]
REQUIRED_PATHS = ["analysis.py", "data.csv", "config.json", "tests/test_reproduction.py", "result.json"]
_HASH = re.compile(r"[a-f0-9]{64}\Z")
_ID = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
_RESULT_KEYS = ("schema_version", "method", "source_binding", "metrics", "units", "text",
                "citations", "assumptions", "unresolved")


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def text_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _copy(value, maximum=65_536):
    pending = [(value, 0)]
    nodes = 0
    while pending:
        item, depth = pending.pop()
        nodes += 1
        if depth > 16 or nodes > 16_384:
            raise ValueError("invalid_reproduction_contract")
        if isinstance(item, dict):
            if any(not isinstance(key, str) for key in item):
                raise ValueError("invalid_reproduction_contract")
            pending.extend((part, depth + 1) for part in item.values())
        elif isinstance(item, list):
            pending.extend((part, depth + 1) for part in item)
        elif item is not None and type(item) not in {str, bool, int, float}:
            raise ValueError("invalid_reproduction_contract")
    try:
        encoded = canonical(value)
        if len(encoded.encode("utf-8")) > maximum:
            raise ValueError()
        return json.loads(encoded)
    except (ValueError, TypeError, UnicodeError, RecursionError):
        raise ValueError("invalid_reproduction_contract") from None


def _object(value, keys):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError("invalid_reproduction_contract")


def _text(value, maximum, *, minimum=1):
    if (not isinstance(value, str) or not minimum <= len(value) <= maximum
            or not value.strip() or "\x00" in value):
        raise ValueError("invalid_reproduction_contract")
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise ValueError("invalid_reproduction_contract") from None


def _finite(value, *, nonnegative=False):
    if (type(value) not in {int, float} or abs(value) > 1e100 or not math.isfinite(value)
            or nonnegative and value < 0):
        raise ValueError("invalid_reproduction_contract")


def source_binding(contract: dict) -> dict[str, str]:
    """A source-envelope digest is safe to put into trusted acceptance criteria."""
    envelope = {key: contract[key] for key in
                ("schema_version", "method", "inputs", "input_units", "paper", "dataset", "target")}
    return {"sha256": text_hash(canonical(envelope))}


def expected_units(contract: dict) -> dict[str, str]:
    from app.agent.verify.offline import _metric_units
    return _metric_units(contract["method"], contract["input_units"])


def _reference_metrics(contract):
    from app.agent.verify.offline import _references
    return _references(contract["method"], contract["inputs"])[0]


# No user content is interpolated into this source. All inputs are JSON/CSV data.
# Fresh processes run only inside the parent sandbox. Temporary files are removed
# before its final snapshot, so verification cannot publish a mutated workspace.
FIXED_TEST_SCRIPT = '''"""Reviewed reproduction checks; execute only in the Medha sandbox."""
import csv
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal, localcontext

ROOT = Path(__file__).resolve().parents[1]


def strict_json(text):
    def invalid(_value):
        raise ValueError("non-finite JSON")

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    return json.loads(text, parse_constant=invalid, object_pairs_hook=pairs)


def reference(text, config):
    reader = csv.reader(io.StringIO(text.lstrip("\\ufeff")), strict=True)
    headers = [value.strip() for value in next(reader)]
    selected = config["columns"]
    names = ([selected["column"]] if config["method"] == "csv_summary"
             else [selected["x_column"], selected["y_column"]])
    indexes = [headers.index(name) for name in names]
    rows, missing, total = [], 0, 0
    for row in reader:
        if not row or all(not value.strip() for value in row):
            continue
        total += 1
        cells = [row[index].strip() for index in indexes]
        if any(not cell for cell in cells):
            missing += 1
        else:
            rows.append([Decimal(str(float(cell))) for cell in cells])
    with localcontext() as precision:
        precision.prec = 50
        n = Decimal(len(rows))
        result = {"count": n, "missing_rows": Decimal(missing), "total_rows": Decimal(total)}
        if config["method"] == "csv_summary":
            values = sorted(row[0] for row in rows)
            mean = sum(values) / n
            middle = len(values) // 2
            median = values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2
            sd = (sum((value - mean) ** 2 for value in values) / (n - 1)).sqrt() if n > 1 else None
            result.update(mean=mean, median=median, minimum=values[0], maximum=values[-1],
                          sample_standard_deviation=sd, standard_error=sd / n.sqrt() if sd is not None else None)
        else:
            xm, ym = sum(row[0] for row in rows) / n, sum(row[1] for row in rows) / n
            slope = sum((x - xm) * (y - ym) for x, y in rows) / sum((x - xm) ** 2 for x, _ in rows)
            intercept = ym - slope * xm
            residual = sum((y - intercept - slope * x) ** 2 for x, y in rows)
            variation = sum((y - ym) ** 2 for _, y in rows)
            result.update(slope=slope, intercept=intercept,
                          r_squared=1 - residual / variation if variation else None,
                          residual_rmse=(residual / n).sqrt(),
                          residual_standard_error=(residual / (n - 2)).sqrt())
    return result


def units(config):
    labels = {name: "count" for name in ("count", "missing_rows", "total_rows")}
    declared = config["input_units"]
    if config["method"] == "csv_summary":
        labels.update({name: declared["column"] for name in
                       ("mean", "median", "minimum", "maximum", "sample_standard_deviation", "standard_error")})
    else:
        x, y = declared["x_column"], declared["y_column"]
        labels.update(slope="1" if x == y else y if x == "1" else y + "/" + x,
                      intercept=y, r_squared="1", residual_rmse=y, residual_standard_error=y)
    return labels


class ReproductionChecks(unittest.TestCase):
    def setUp(self):
        self.config_text = (ROOT / "config.json").read_text(encoding="utf-8")
        self.config = strict_json(self.config_text)
        self.original = (ROOT / "data.csv").read_text(encoding="utf-8")

    def run_fresh(self, data):
        with tempfile.TemporaryDirectory(prefix="reproduction-check-", dir=ROOT) as directory:
            path = Path(directory)
            (path / "analysis.py").write_text((ROOT / "analysis.py").read_text(encoding="utf-8"), encoding="utf-8")
            (path / "data.csv").write_text(data, encoding="utf-8")
            (path / "config.json").write_text(self.config_text, encoding="utf-8")
            completed = subprocess.run([sys.executable, "-I", "-S", "-B", str(path / "analysis.py")],
                                       cwd=path, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL, timeout=5, check=False,
                                       env={"PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(path)})
            self.assertEqual(completed.returncode, 0, "analysis.py must complete successfully")
            output = path / "result.json"
            self.assertFalse(output.is_symlink(), "result.json must be a regular file")
            self.assertTrue(output.is_file(), "analysis.py must write result.json")
            self.assertLessEqual(output.stat().st_size, 16384)
            value = strict_json(output.read_text(encoding="utf-8"))
            self.assertEqual(value["schema_version"], 1)
            self.assertEqual(value["method"], self.config["method"])
            self.assertEqual(value["source_binding"], self.config["source_binding"])
            self.assertEqual(value["units"], units(self.config))
            expected = reference(data, self.config)
            self.assertEqual(set(value["metrics"]), set(expected))
            for name, required in expected.items():
                observed = value["metrics"][name]
                if required is None:
                    self.assertIsNone(observed, name)
                    continue
                self.assertIn(type(observed), (int, float), name)
                self.assertTrue(math.isfinite(observed), name)
                error = abs(Decimal(str(observed)) - required)
                tolerance = (Decimal(0) if name in {"count", "missing_rows", "total_rows"}
                             else max(Decimal("1e-9"), abs(required) * Decimal("1e-6")))
                self.assertLessEqual(error, tolerance, name)
            return value

    def altered(self, second):
        headers = [value.strip() for value in next(csv.reader(io.StringIO(self.original.lstrip("\\ufeff"))))]
        output = io.StringIO()
        writer = csv.writer(output, lineterminator="\\n")
        writer.writerow(headers)
        columns = self.config["columns"]
        if self.config["method"] == "csv_summary":
            observations = [-4, 0, 3, 10] if second else [7, 1, 9, 3, None]
            for number in observations:
                row = ["999"] * len(headers)
                row[headers.index(columns["column"])] = "" if number is None else str(number)
                writer.writerow(row)
        else:
            observations = [(-2, 9), (0, -1), (1, 2), (6, 18)] if second else [(-3, 8), (-1, 1), (2, 7), (5, 14), (8, None)]
            for x, y in observations:
                row = ["999"] * len(headers)
                row[headers.index(columns["x_column"])] = str(x)
                row[headers.index(columns["y_column"])] = "" if y is None else str(y)
                writer.writerow(row)
        return output.getvalue()

    def test_original_dataset_and_export(self):
        fresh = self.run_fresh(self.original)
        exported = strict_json((ROOT / "result.json").read_text(encoding="utf-8"))
        self.assertEqual(exported["metrics"], fresh["metrics"], "exported metrics must equal a fresh execution")
        self.assertEqual(exported["units"], fresh["units"])
        self.assertEqual(exported["source_binding"], fresh["source_binding"])

    def test_altered_dataset_one(self):
        self.run_fresh(self.altered(False))

    def test_altered_dataset_two(self):
        self.run_fresh(self.altered(True))
'''


def _required_criteria(contract):
    target = {"source": "workspace", "path": "result.json"}
    binding = source_binding(contract)
    return [
        {"description": "Preserve the frozen source/configuration/test files and validate the declared result contract.",
         "verifier": "reproduction_check", "arguments": {"source_binding": binding, "target": target}},
        {"description": "Check calculated values and units independently against the exact selected dataset.",
         "verifier": "numeric_check", "arguments": {"source_binding": binding, "target": target}},
        {"description": "Resolve the paper citation to an owned stored passage and an exact quoted span.",
         "verifier": "citation_check", "arguments": {"target": target, "minimum_citations": 1}},
        {"description": "Review the complete workspace and execute the three fixed reproduction checks in the sandbox.",
         "verifier": "code_review_check", "arguments": {"language": "python", "paths": REQUIRED_PATHS,
             "tests": {"command": TEST_COMMAND, "minimum_tests": 3}}},
    ]


def build_contract(*, method: str, inputs: dict, input_units: dict, paper: dict, dataset: dict, target: dict) -> dict:
    """Create a canonical immutable contract from already owner-authorized sources."""
    data = _copy({"schema_version": 1, "method": method, "inputs": inputs, "input_units": input_units,
                  "paper": paper, "dataset": dataset, "target": target})
    if not isinstance(method, str) or method not in METHODS:
        raise ValueError("unsupported_reproduction_method")
    inputs, input_units, paper, dataset, target = (data[key] for key in
                                                  ("inputs", "input_units", "paper", "dataset", "target"))
    columns = {"column"} if method == "csv_summary" else {"x_column", "y_column"}
    _object(inputs, columns | {"csv_text"})
    _text(inputs["csv_text"], MAX_CSV_BYTES)
    if len(inputs["csv_text"].encode("utf-8")) > MAX_CSV_BYTES:
        raise ValueError("reproduction_dataset_too_large")
    for name in columns:
        _text(inputs[name], 80)
    _object(input_units, columns)
    for value in input_units.values():
        _text(value, 64)
        if value != value.strip() or any(ord(character) < 32 for character in value):
            raise ValueError("invalid_reproduction_units")
    try:
        data["inputs"] = computations.normalise_inputs(method, inputs)
        units = expected_units(data)
        if any(len(value) > 64 for value in units.values()):
            raise ValueError()
        references = _reference_metrics(data)
    except (ValueError, TypeError, ArithmeticError):
        raise ValueError("invalid_reproduction_inputs") from None
    _object(paper, {"document_id", "filename", "sha256", "passage_id", "page", "passage", "passage_sha256", "quote"})
    _object(dataset, {"document_id", "filename", "sha256", "text_sha256"})
    for source in (paper, dataset):
        if not isinstance(source["document_id"], str) or not _ID.fullmatch(source["document_id"]):
            raise ValueError("invalid_reproduction_source")
        _text(source["filename"], 255)
        if not isinstance(source["sha256"], str) or not _HASH.fullmatch(source["sha256"]):
            raise ValueError("invalid_reproduction_source")
    if paper["document_id"] == dataset["document_id"]:
        raise ValueError("invalid_reproduction_source")
    if not isinstance(paper["passage_id"], str) or not _ID.fullmatch(paper["passage_id"]):
        raise ValueError("invalid_reproduction_source")
    if paper["page"] is not None and (type(paper["page"]) is not int or not 1 <= paper["page"] <= 150):
        raise ValueError("invalid_reproduction_source")
    _text(paper["passage"], 8192)
    _text(paper["quote"], 2000)
    if (paper["quote"] not in paper["passage"] or paper["passage_sha256"] != text_hash(paper["passage"])
            or dataset["text_sha256"] != text_hash(inputs["csv_text"])):
        raise ValueError("reproduction_source_mismatch")
    _object(target, {"metric", "value", "absolute_tolerance"})
    if not isinstance(target["metric"], str) or target["metric"] not in references or references[target["metric"]] is None:
        raise ValueError("unsupported_reproduction_metric")
    _finite(target["value"])
    _finite(target["absolute_tolerance"], nonnegative=True)
    config = {"schema_version": 1, "method": method, "columns": {key: data["inputs"][key] for key in sorted(columns)},
              "input_units": input_units, "expected_units": units, "source_binding": source_binding(data),
              "paper": {key: value for key, value in paper.items() if key != "passage"}, "dataset": dataset,
              "target": target, "required_result_keys": list(_RESULT_KEYS)}
    config_text = canonical(config) + "\n"
    if len(config_text.encode("utf-8")) > 8192 or len(FIXED_TEST_SCRIPT.encode("utf-8")) > 8192:
        raise ValueError("reproduction_seed_too_large")
    data["seed_files"] = {"data.csv": data["inputs"]["csv_text"], "config.json": config_text,
                          "tests/test_reproduction.py": FIXED_TEST_SCRIPT}
    data["required_criteria"] = _required_criteria(data)
    data["binding_sha256"] = text_hash(canonical(data))
    return _copy(data)


def validate_contract(value: dict) -> dict:
    """Reject edited seed code, weakened criteria, stale hashes and unknown fields."""
    copied = _copy(value)
    _object(copied, {"schema_version", "method", "inputs", "input_units", "paper", "dataset", "target",
                     "seed_files", "required_criteria", "binding_sha256"})
    if type(copied["schema_version"]) is not int or copied["schema_version"] != 1:
        raise ValueError("invalid_reproduction_contract")
    rebuilt = build_contract(**{key: copied[key] for key in
                               ("method", "inputs", "input_units", "paper", "dataset", "target")})
    if canonical(copied) != canonical(rebuilt):
        raise ValueError("reproduction_contract_mismatch")
    return rebuilt


def result_schema(contract: dict) -> dict:
    contract = validate_contract(contract)
    metrics = _reference_metrics(contract)
    metric_schemas = {name: {"type": "null"} if value is None else {"type": "number", "minimum": -1e100, "maximum": 1e100}
                      for name, value in metrics.items()}
    units = expected_units(contract)
    paper = contract["paper"]
    citation = {"passage_id": paper["passage_id"], "quote": paper["quote"],
                "source_sha256": paper["sha256"], "passage_sha256": paper["passage_sha256"]}

    def obj(properties):
        return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}

    return obj({"schema_version": {"type": "integer", "const": 1}, "method": {"const": contract["method"]},
        "source_binding": obj({"sha256": {"const": source_binding(contract)["sha256"]}}),
        "metrics": obj(metric_schemas), "units": obj({name: {"const": unit} for name, unit in units.items()}),
        "text": {"type": "string", "minLength": 1, "maxLength": 8192},
        "citations": {"type": "array", "minItems": 1, "maxItems": 1,
                      "items": obj({key: {"const": value} for key, value in citation.items()})},
        "assumptions": {"type": "array", "minItems": 1, "maxItems": 12,
                        "items": {"type": "string", "minLength": 1, "maxLength": 500}},
        "unresolved": {"type": "array", "maxItems": 12,
                       "items": {"type": "string", "minLength": 1, "maxLength": 500}}})


def validate_result(contract: dict, value) -> dict:
    """Check structure/provenance only; numeric_arguments supplies independent math."""
    from app.agent.verify.offline import strict_json
    contract = validate_contract(contract)
    try:
        result = strict_json(value, MAX_RESULT_BYTES) if isinstance(value, str) else _copy(value, MAX_RESULT_BYTES)
        jsonschema.Draft202012Validator(result_schema(contract)).validate(result)
        quote, passage_id = contract["paper"]["quote"], contract["paper"]["passage_id"]
        if quote not in result["text"] or f"[cite:{passage_id}]" not in result["text"]:
            raise ValueError()
        if any(not item.strip() for key in ("assumptions", "unresolved") for item in result[key]):
            raise ValueError()
        return _copy(result, MAX_RESULT_BYTES)
    except (ValueError, TypeError, KeyError, jsonschema.ValidationError, RecursionError):
        raise ValueError("invalid_reproduction_result") from None


def numeric_arguments(contract: dict) -> dict:
    contract = validate_contract(contract)
    checks = []
    for metric, reference in _reference_metrics(contract).items():
        if reference is None:
            continue  # The result schema requires null for this undefined value.
        count = metric in {"count", "missing_rows", "total_rows"}
        checks.append({"metric": metric, "value_pointer": f"/metrics/{metric}", "unit_pointer": f"/units/{metric}",
                       "absolute_tolerance": 0 if count else 1e-9, "relative_tolerance": 0 if count else 1e-6})
    return {"tool": contract["method"], "inputs": contract["inputs"], "input_units": contract["input_units"],
            "checks": checks, "target": {"source": "workspace", "path": "result.json"}}


def compare_paper_target(contract: dict, value) -> dict:
    contract = validate_contract(contract)
    result = validate_result(contract, value)
    target = contract["target"]
    observed = Decimal(str(result["metrics"][target["metric"]]))
    expected = Decimal(str(target["value"]))
    error, tolerance = abs(observed - expected), Decimal(str(target["absolute_tolerance"]))
    return {"metric": target["metric"], "observed": result["metrics"][target["metric"]], "target": target["value"],
            "difference": float(error), "absolute_tolerance": target["absolute_tolerance"],
            "unit": result["units"][target["metric"]], "status": "matched" if error <= tolerance else "different",
            "scope": "numeric_agreement_only"}
