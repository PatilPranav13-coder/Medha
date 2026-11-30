"""Interpret a small, finite language of scalar equations and test assertions."""
from __future__ import annotations

import ast
import itertools
import json
import keyword
import math
import operator
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

MAX_SPEC_BYTES = 16_384
MAX_CASES = 64
MAX_FIELDS = 8
MAX_EXPR_LENGTH = 200
MAX_EXPR_NODES = 48
MAX_WORK = 32_768
IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,31}\Z", re.ASCII)
EXPRESSION = re.compile(r"[a-zA-Z0-9_+*/()., \-]+\Z", re.ASCII)
CONSTANTS = {"pi": math.pi, "e": math.e}


class ExperimentError(ValueError):
    """A numerical or specification error safe to display in the research client."""


@dataclass(frozen=True)
class Operation:
    apply: Callable[..., float]
    arity: int


# Every operation consumes one or two bounded floats. No operation resolves an
# attribute, imports a module, invokes user code, allocates an array or starts I/O.
FUNCTIONS = {
    "abs": Operation(abs, 1), "sqrt": Operation(math.sqrt, 1),
    "log": Operation(math.log, 1), "log10": Operation(math.log10, 1),
    "exp": Operation(math.exp, 1), "sin": Operation(math.sin, 1),
    "cos": Operation(math.cos, 1), "tan": Operation(math.tan, 1),
    "min": Operation(min, 2), "max": Operation(max, 2),
    "hypot": Operation(math.hypot, 2),
}
BINARY = {ast.Add: Operation(operator.add, 2), ast.Sub: Operation(operator.sub, 2),
          ast.Mult: Operation(operator.mul, 2), ast.Div: Operation(operator.truediv, 2),
          ast.Pow: Operation(math.pow, 2)}
UNARY = {ast.UAdd: Operation(operator.pos, 1), ast.USub: Operation(operator.neg, 1)}
COMPARISONS = {"eq": operator.eq, "lt": operator.lt, "le": operator.le,
               "gt": operator.gt, "ge": operator.ge}
Instruction = float | str | Operation


def decode_spec(raw: bytes) -> dict[str, Any]:
    """Bound and decode a request before resolving variable names or arithmetic."""
    if len(raw) > MAX_SPEC_BYTES:
        raise ExperimentError("Experiment JSON exceeds 16 KiB.")

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        record: dict[str, Any] = {}
        for key, value in pairs:
            if key in record:
                raise ExperimentError("Duplicate keys are not allowed.")
            record[key] = value
        return record

    def invalid_constant(_: str) -> None:
        raise ExperimentError("Only finite real numbers are supported.")

    try:
        result = json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_constant=invalid_constant)
    except ExperimentError:
        raise
    except (ValueError, RecursionError):
        raise ExperimentError("Experiment must be valid UTF-8 JSON.") from None
    if not isinstance(result, dict):
        raise ExperimentError("Experiment must be a JSON object.")
    return result


def _number(value: Any) -> float:
    if type(value) not in (int, float):
        raise ExperimentError("Only finite real numbers are supported.")
    try:
        number = float(value)
    except OverflowError:
        raise ExperimentError("Number is outside the finite float range.") from None
    if not math.isfinite(number):
        raise ExperimentError("Only finite real numbers are supported.")
    return number


def _names(record: Any, minimum: int) -> dict[str, Any]:
    if type(record) is not dict or not minimum <= len(record) <= MAX_FIELDS:
        raise ExperimentError(f"Expected an object with {minimum} to {MAX_FIELDS} named entries.")
    for name in record:
        if (type(name) is not str or not IDENTIFIER.fullmatch(name) or keyword.iskeyword(name)
                or name in CONSTANTS or name in FUNCTIONS):
            raise ExperimentError("Choose a short variable name distinct from reserved names.")
    return record


def _formula(text: Any, names: set[str]) -> list[Instruction]:
    if (type(text) is not str or not 1 <= len(text) <= MAX_EXPR_LENGTH
            or not EXPRESSION.fullmatch(text)):
        raise ExperimentError("Use an arithmetic expression of at most 200 ASCII characters.")
    try:
        tree = ast.parse(text.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError):
        raise ExperimentError("Invalid arithmetic expression.") from None
    if sum(1 for _ in ast.walk(tree)) > MAX_EXPR_NODES:
        raise ExperimentError("Expression is too complex.")
    instructions: list[Instruction] = []

    def visit(node: ast.AST) -> None:
        if isinstance(node, ast.Constant):
            instructions.append(_number(node.value))
        elif isinstance(node, ast.Name) and node.id in names:
            instructions.append(node.id)
        elif isinstance(node, ast.Name) and node.id in CONSTANTS:
            instructions.append(CONSTANTS[node.id])
        elif isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            visit(node.left)
            visit(node.right)
            instructions.append(BINARY[type(node.op)])
        elif isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
            visit(node.operand)
            instructions.append(UNARY[type(node.op)])
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS:
            function = FUNCTIONS[node.func.id]
            if node.keywords or len(node.args) != function.arity:
                raise ExperimentError("Math function called with the wrong arguments.")
            for argument in node.args:
                visit(argument)
            instructions.append(function)
        else:
            raise ExperimentError("Unknown variable, function or unsupported expression.")

    visit(tree)
    return instructions


def _calculate(program: list[Instruction], variables: dict[str, float]) -> float:
    stack: list[float] = []
    for part in program:
        if isinstance(part, Operation):
            rhs = stack.pop()
            value = part.apply(rhs) if part.arity == 1 else part.apply(stack.pop(), rhs)
            stack.append(_number(value))
        elif isinstance(part, str):
            stack.append(variables[part])
        else:
            stack.append(part)
    return stack.pop()


@dataclass(frozen=True)
class Check:
    name: str
    left: list[Instruction]
    right: list[Instruction]
    op: str
    atol: float

    def run(self, variables: dict[str, float]) -> dict[str, Any]:
        left = _calculate(self.left, variables)
        right = _calculate(self.right, variables)
        if self.op == "approx":
            passed = math.isclose(left, right, rel_tol=0.0, abs_tol=self.atol)
        else:
            passed = COMPARISONS[self.op](left, right)
        return {"name": self.name, "left": left, "right": right, "passed": passed}


def _checks(raw: Any, names: set[str]) -> list[Check]:
    if type(raw) is not list or not 1 <= len(raw) <= MAX_FIELDS:
        raise ExperimentError("Provide between one and eight checks.")
    checks = []
    used_names: set[str] = set()
    required = {"name", "left", "op", "right"}
    for item in raw:
        if type(item) is not dict or not 4 <= len(item) <= 5 or not required <= item.keys():
            raise ExperimentError("Each check needs a name, left, op and right.")
        name, op = item["name"], item["op"]
        if type(name) is not str or not 1 <= len(name) <= 48 or not name.isprintable() or not name.strip():
            raise ExperimentError("Use a check name of 1 to 48 printable characters.")
        if name in used_names:
            raise ExperimentError("Check names must be distinct.")
        used_names.add(name)
        if type(op) is not str or (op != "approx" and op not in COMPARISONS):
            raise ExperimentError("Unknown comparison operator.")
        if set(item) - required - ({"atol"} if op == "approx" else set()):
            raise ExperimentError("Unexpected check field.")
        atol = _number(item.get("atol", 1e-9))
        if atol < 0:
            raise ExperimentError("Absolute tolerance must be non-negative.")
        checks.append(Check(name, _formula(item["left"], names), _formula(item["right"], names), op, atol))
    return checks


@dataclass(frozen=True)
class Plan:
    inputs: tuple[str, ...]
    axes: list[list[float]]
    programs: dict[str, list[Instruction]]
    order: list[str]
    checks: list[Check]


def prepare_experiment(spec: dict[str, Any]) -> Plan:
    """Validate bounds and compile expressions without calculating any results."""
    if type(spec) is not dict or len(spec) != 3 or set(spec) != {"parameters", "formulas", "checks"}:
        raise ExperimentError("An experiment needs exactly parameters, formulas and checks.")
    parameters = _names(spec["parameters"], 0)
    outputs = _names(spec["formulas"], 1)
    if parameters.keys() & outputs.keys():
        raise ExperimentError("Parameters and formula names must be distinct.")
    case_count = 1
    axes = []
    for values in parameters.values():
        if type(values) is not list or not 1 <= len(values) <= MAX_CASES:
            raise ExperimentError("Each parameter needs 1 to 64 values.")
        case_count *= len(values)
        if case_count > MAX_CASES:
            raise ExperimentError("The sweep exceeds 64 cases.")
        axes.append([_number(value) for value in values])

    # Resolve dependencies once. A JSON serializer is free to reorder object keys.
    names = set(parameters) | set(outputs)
    programs = {key: _formula(value, names) for key, value in outputs.items()}
    checks = _checks(spec["checks"], names)
    cost = sum(map(len, programs.values())) + sum(len(c.left) + len(c.right) + 1 for c in checks)
    if case_count * cost > MAX_WORK:
        raise ExperimentError("The experiment exceeds the arithmetic work budget.")
    dependencies = {key: {part for part in code if isinstance(part, str) and part in outputs}
                    for key, code in programs.items()}
    order: list[str] = []
    while dependencies:
        ready = [key for key, deps in dependencies.items() if deps.issubset(order)]
        if not ready:
            raise ExperimentError("Formula dependencies contain a cycle.")
        order.extend(ready)
        for key in ready:
            del dependencies[key]
    return Plan(tuple(parameters), axes, programs, order, checks)


def run_experiment(spec: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a Cartesian sweep in declared parameter order and check each case."""
    plan = prepare_experiment(spec)
    cases = []
    failures = 0
    for case_number, values in enumerate(itertools.product(*plan.axes), 1):
        inputs = dict(zip(plan.inputs, values))
        variables = inputs.copy()
        try:
            for key in plan.order:
                variables[key] = _calculate(plan.programs[key], variables)
            results = [check.run(variables) for check in plan.checks]
        except (ArithmeticError, ValueError):
            raise ExperimentError(f"Case {case_number} encountered a domain, range or division error.") from None
        failures += sum(not result["passed"] for result in results)
        cases.append({"parameters": inputs, "outputs": {key: variables[key] for key in plan.programs},
                      "checks": results})
    return {"version": 1, "passed": failures == 0, "case_count": len(cases),
            "check_count": len(cases) * len(plan.checks), "failure_count": failures, "cases": cases}
