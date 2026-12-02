"""Score a proposed scalar research law at sealed settings with bounded real arithmetic."""
from __future__ import annotations

import ast
import math
import re

FUNCTIONS = {"sqrt": math.sqrt, "log": math.log, "exp": math.exp}
SYNTAX = ("Before the final RESULT lines, write one LAW: line containing your general scalar expression. "
          "Use the named variables, decimal constants, parentheses, +, -, *, /, **, sqrt, log or exp. "
          "Here log denotes the natural logarithm. The law is tested at additional settings.")


def bounded(value: object) -> bool:
    return type(value) in {int,float} and abs(value) <= 1e100 and math.isfinite(value)


def validate(spec: dict) -> None:
    if not isinstance(spec,dict):
        raise ValueError("Invalid law specification")
    names, probes = spec.get("variables"), spec.get("probes")
    if (not isinstance(names,list) or not 1 <= len(names) <= 8
            or any(not isinstance(s,str) or not re.fullmatch(r"[a-z][a-z0-9]{0,11}",s) or s in FUNCTIONS for s in names)
            or len(set(names)) != len(names) or not isinstance(probes,list) or not 4 <= len(probes) <= 32):
        raise ValueError("Invalid law variables or number of probes")
    inputs, outputs = set(), set()
    for p in probes:
        if (not isinstance(p,dict) or not isinstance(p.get("at"),list) or len(p["at"]) != len(names)
                or not all(bounded(v) for v in p["at"]) or not bounded(p.get("value"))):
            raise ValueError("Invalid law probe")
        inputs.add(tuple(p["at"]))
        outputs.add(p["value"])
    if len(inputs) != len(probes) or len(outputs) < 2:
        raise ValueError("Law probes must have distinct settings and a variable response")


def evaluate(node: ast.expr, env: dict[str,float]) -> float:
    if isinstance(node,ast.Name):
        # A paper may typeset a variable as L while the response uses l, or vice versa.
        return env[node.id.lower()]
    if isinstance(node,ast.Constant) and bounded(node.value):
        return float(node.value)
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
        v = evaluate(node.operand,env)
        return -v if isinstance(node.op,ast.USub) else v
    if isinstance(node,ast.BinOp):
        a,b = evaluate(node.left,env),evaluate(node.right,env)
        if isinstance(node.op,ast.Add):
            value = a+b
        elif isinstance(node.op,ast.Sub):
            value = a-b
        elif isinstance(node.op,ast.Mult):
            value = a*b
        elif isinstance(node.op,ast.Div):
            value = a/b
        elif isinstance(node.op,ast.Pow) and abs(b) <= 16:
            value = math.pow(a,b)
        else:
            raise ValueError("Unsupported operation")
    elif (isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in FUNCTIONS
          and len(node.args)==1 and not node.keywords):
        value = FUNCTIONS[node.func.id](evaluate(node.args[0],env))
    else:
        raise ValueError("Unsupported arithmetic syntax")
    if not bounded(value):
        raise ValueError("Nonfinite or excessive intermediate result")
    return value


def agrees(answer: str, spec: dict) -> bool:
    lines = [line.strip()[4:].strip() for line in answer.splitlines() if line.strip().startswith("LAW:")]
    if len(lines)!=1 or not re.fullmatch(r"[A-Za-z0-9.+*/() \t-]{1,256}",lines[0]):
        return False
    try:
        tree = ast.parse(lines[0],mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 96:
            return False
        # Interpret the small expression tree; never compile or execute a participant's text.
        return all(math.isclose(evaluate(tree.body,dict(zip(spec["variables"],map(float,p["at"]),strict=True))),
                                p["value"],rel_tol=1e-6,abs_tol=1e-8) for p in spec["probes"])
    except (SyntaxError, ValueError, ArithmeticError, KeyError, RecursionError):
        return False
