"""Offline contract and boundary tests for the numerical experiment runner."""
from __future__ import annotations

import contextlib
import io
import json
import math
import unittest
from pathlib import Path
from typing import Any

from research_lab import MAX_SPEC_BYTES, ExperimentError, decode_spec, run_experiment
from research_lab.__main__ import main

EXAMPLE = Path(__file__).parent / "examples" / "cooling.json"


def trial(expression: str = "x * 2") -> dict[str, Any]:
    return {"parameters": {"x": [1, 2]}, "formulas": {"a": expression},
            "checks": [{"name": "double", "left": "a", "op": "eq", "right": "2*x"}]}


class ExperimentTests(unittest.TestCase):
    def test_cli_runs_reference_cooling_experiment(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main([str(EXAMPLE)]), 0)
        result = json.loads(output.getvalue())
        self.assertEqual((result["case_count"], result["check_count"], result["failure_count"]), (3, 6, 0))
        self.assertAlmostEqual(result["cases"][1]["outputs"]["temperature_c"], 42.07276647028654)

    def test_sweep_combines_every_input_and_reports_failed_checks(self) -> None:
        spec = trial("x*y")
        spec["parameters"]["y"] = [2, 3]
        result = run_experiment(spec)
        self.assertFalse(result["passed"])
        self.assertEqual((result["case_count"], result["failure_count"]), (4, 2))
        self.assertEqual([case["outputs"]["a"] for case in result["cases"]], [2, 3, 4, 6])
        self.assertEqual(result["cases"][1]["checks"][0],
                         {"name": "double", "passed": False, "left": 3.0, "right": 2.0})

    def test_independent_of_formula_order_with_no_parameter_axes(self) -> None:
        spec = {"parameters": {}, "formulas": {"a": "sqrt(b)", "b": "3**2+4**2"},
                "checks": [{"name": "Length", "left": "a", "op": "approx", "right": "5"}]}
        self.assertTrue(run_experiment(spec)["passed"])
        spec["formulas"]["b"] = "a"
        with self.assertRaisesRegex(ExperimentError, "cycle"):
            run_experiment(spec)

    def test_numeric_semantics_and_absolute_tolerance(self) -> None:
        spec = trial("-(2**2) + max(1,2)*3 - 1/2 + cos(pi)")
        spec["checks"] = [{"name": "rounding", "left": "a", "op": "approx", "right": "0.51", "atol": 0.02}]
        self.assertTrue(run_experiment(spec)["passed"])
        spec["checks"][0]["atol"] = 0.005
        self.assertFalse(run_experiment(spec)["passed"])
        spec["checks"][0].update(left="1000000000000000", right="1000000000000001", atol=0)
        self.assertFalse(run_experiment(spec)["passed"])

    def test_only_scalar_math_is_accepted(self) -> None:
        for value in ("read(x)", "x.value", "x[0]", "1 if x else 2", "x and 2",
                      "(x, 1)", "True", "1j", "sqrt(x, 2)", "sqrt(*x)", "sqrt(y=2)",
                      "lambda: 1", "unknown", "1#comment", "π", "0 or 1", "x // 2"):
            with self.subTest(value=value), self.assertRaises(ExperimentError):
                run_experiment(trial(value))

    def test_only_finite_real_inputs_and_intermediates(self) -> None:
        for value in (None, True, "2", [], {}, math.inf, math.nan, 10**500):
            with self.subTest(value=type(value)), self.assertRaises(ExperimentError):
                spec = trial()
                spec["parameters"]["x"] = [value]
                run_experiment(spec)
        for value in ("1e999", "1/(x-2)", "sqrt(-1)", "10**999999999", "1e308*2/2"):
            with self.subTest(value=value), self.assertRaises(ExperimentError):
                run_experiment(trial(value))

    def test_resource_limits_apply_before_calculation(self) -> None:
        for axes in ({"x": []}, {"x": [1] * 65}, {"x": [1] * 8, "y": [1] * 9},
                     {f"x{i}": [1] for i in range(9)}):
            with self.subTest(axes=len(axes)), self.assertRaises(ExperimentError):
                spec = trial("1")
                spec["parameters"] = axes
                run_experiment(spec)
        for expression in ("1" * 201, "+".join(["1"] * 20)):
            with self.subTest(value=len(expression)), self.assertRaises(ExperimentError):
                run_experiment(trial(expression))
        long_sum = "+".join(["1"] * 16)
        spec = {"parameters": {"x": list(range(64))}, "formulas": {f"a{i}": long_sum for i in range(8)},
                "checks": [{"name": f"c{i}", "left": long_sum, "right": long_sum, "op": "eq"} for i in range(8)]}
        with self.assertRaisesRegex(ExperimentError, "work budget"):
            run_experiment(spec)

    def test_schema_keys_names_and_check_limits(self) -> None:
        for key in ("pi", "sqrt", "__x", "a.b", "True", "x" * 33, "a"):
            with self.subTest(key=key), self.assertRaises(ExperimentError):
                spec = trial("1")
                spec["checks"][0]["right"] = "1"
                spec["parameters"] = {key: [1]}
                run_experiment(spec)
        for key, value in (("op", "ne"), ("op", []), ("name", ""), ("name", "x\n"),
                           ("name", "x" * 49), ("unused", 5), ("atol", 1)):
            with self.subTest(key=key), self.assertRaises(ExperimentError):
                spec = trial()
                spec["checks"][0][key] = value
                run_experiment(spec)
        for section, value in (("formulas", {}), ("formulas", {f"n{i}": "1" for i in range(9)}),
                               ("checks", []), ("checks", trial()["checks"] * 2), ("checks", [1] * 9),
                               ("unknown", "private")):
            with self.subTest(section=section), self.assertRaises(ExperimentError):
                spec = trial()
                spec[section] = value
                run_experiment(spec)

    def test_wire_decoder_rejects_unbounded_ambiguous_and_malformed_json(self) -> None:
        for raw in (b" " * (MAX_SPEC_BYTES + 1), b'{"x":1,"x":2}', b'{"x":NaN}', b"[1]",
                    b"not json", b"[" * 2000 + b"]" * 2000, bytes([255])):
            with self.subTest(length=len(raw)), self.assertRaises(ExperimentError):
                decode_spec(raw)
        self.assertEqual(decode_spec(json.dumps(trial()).encode()), trial())


if __name__ == "__main__":
    unittest.main()
