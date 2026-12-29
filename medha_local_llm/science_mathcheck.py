"""Check explicit arithmetic in a native scientific answer, independently of its scientific interpretation."""

from __future__ import annotations

import ast
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, DecimalException, localcontext
from typing import Literal, TypedDict

Status = Literal["unchecked", "arithmetic_verified", "arithmetic_corrected"]


class MathCheck(TypedDict):
    raw_answer: str
    answer: str
    status: Status
    reason: str
    expression: str | None


NUM = r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
SIGNED = rf"[+-]?{NUM}"
QUESTION_NUMBER = re.compile(rf"(?<![\w.,+^\-]){SIGNED}(?![0-9]|[eE][+-]?[0-9]|\.[0-9]|,[0-9])")
RHS = re.compile(rf"\s*(?P<number>{SIGNED})\s*(?P<unit>[a-zA-Z0-9²³Ω%/^ ]*?)\s*[.]?\s*$")
SAFE_EXPRESSION = re.compile(r"(?:[0-9. +*/()\-]|sqrt)+")
TRANSLATION = str.maketrans({"×": "*", "÷": "/", "−": "-", "·": "*"})
# Six physical dimensions, followed by scale exponents for 2, 3, and 5. Keeping scale in the
# signature prevents correcting e.g. an m/s calculation reported as km/s without a conversion.
Unit = tuple[int, ...]
SCALAR: Unit = (0,) * 9


def _unit(*, mass=0, length=0, time=0, current=0, temperature=0, count=0, decade=0) -> Unit:
    return (mass, length, time, current, temperature, count, decade, 0, decade)


def _combine(a: Unit, b: Unit, sign: int) -> Unit:
    return tuple(x + sign * y for x, y in zip(a, b, strict=True))


UNITS = {
    "": SCALAR,
    "fraction": SCALAR,
    "dimensionless": SCALAR,
    "%": _unit(decade=-2),
    "kg": _unit(mass=1),
    "g": _unit(mass=1, decade=-3),
    "mg": _unit(mass=1, decade=-6),
    "m": _unit(length=1),
    "cm": _unit(length=1, decade=-2),
    "mm": _unit(length=1, decade=-3),
    "km": _unit(length=1, decade=3),
    "s": _unit(time=1),
    "s2": _unit(time=2),
    "ms": _unit(time=1, decade=-3),
    "min": (0, 0, 1, 0, 0, 0, 2, 1, 1),
    "h": (0, 0, 1, 0, 0, 0, 4, 2, 2),
    "day": (0, 0, 1, 0, 0, 0, 7, 3, 2),
    "K": _unit(temperature=1),
    "A": _unit(current=1),
    "mA": _unit(current=1, decade=-3),
    "m2": _unit(length=2),
    "cm2": _unit(length=2, decade=-4),
    "mm2": _unit(length=2, decade=-6),
    "m3": _unit(length=3),
    "cm3": _unit(length=3, decade=-6),
    "L": _unit(length=3, decade=-3),
    "mL": _unit(length=3, decade=-6),
    "count": _unit(count=1),
    "counts": _unit(count=1),
    "J": _unit(mass=1, length=2, time=-2),
    "N": _unit(mass=1, length=1, time=-2),
    "kJ": _unit(mass=1, length=2, time=-2, decade=3),
    "mN": _unit(mass=1, length=1, time=-2, decade=-3),
    "Pa": _unit(mass=1, length=-1, time=-2),
    "kPa": _unit(mass=1, length=-1, time=-2, decade=3),
    "V": _unit(mass=1, length=2, time=-3, current=-1),
    "mV": _unit(mass=1, length=2, time=-3, current=-1, decade=-3),
    "kohm": _unit(mass=1, length=2, time=-3, current=-2, decade=3),
    "S": _unit(mass=-1, length=-2, time=3, current=2),
    "ohm": _unit(mass=1, length=2, time=-3, current=-2),
    "ohms": _unit(mass=1, length=2, time=-3, current=-2),
    "W": _unit(mass=1, length=2, time=-3),
    "mW": _unit(mass=1, length=2, time=-3, decade=-3),
}
ALIASES = {
    "kilometres": "km", "kilometers": "km", "kilometre": "km", "kilometer": "km",
    "centimetres": "cm", "centimeters": "cm", "centimetre": "cm", "centimeter": "cm",
    "millimetres": "mm", "millimeters": "mm", "millimetre": "mm", "millimeter": "mm",
    "kilograms": "kg", "kilogram": "kg", "gram": "g",
    "newtons": "N", "newton": "N", "pascals": "Pa", "pascal": "Pa",
    "amperes": "A", "ampere": "A", "amp": "A", "volt": "V",
    "watt": "W", "watts": "W", "joule": "J", "kilojoules": "kJ",
    "hour": "h", "minute": "min",
    "kohms": "kohm", "kΩ": "kohm", "kilohms": "kohm", "kilohm": "kohm",
    "metres": "m",
    "metre": "m",
    "meters": "m",
    "meter": "m",
    "seconds": "s",
    "second": "s",
    "hours": "h",
    "days": "day",
    "minutes": "min",
    "grams": "g",
    "volts": "V",
    "amps": "A",
    "litres": "L",
    "liters": "L",
    "joules": "J",
    "Ω": "ohm",
    "samples": "fraction",
    "readings": "fraction",
    "measurements": "fraction",
    "replicates": "fraction",
    "observations": "fraction",
}
NAMES = "|".join(re.escape(name) for name in sorted({*UNITS, *ALIASES} - {""}, key=len, reverse=True))
# Use the same unit grammar for supplied measurements and requested results.
# Never accept a valid prefix of an unsupported product, power or quotient.
_UNIT_TOKEN = (
    rf"(?P<unit>(?:{NAMES})(?:\s*(?:/|\bper\b)\s*(?:{NAMES}))?)"
    r"(?![\w²³]|\s*(?:[/^·*×]|\b(?:per|squared|cubed)\b))"
)
QUESTION_UNIT = re.compile(r"\s*(?:independent\s+)?" + _UNIT_TOKEN)
_OUTPUT_UNIT = re.compile(_UNIT_TOKEN)
_UNIT_START = re.compile(rf"(?:{NAMES})(?!\w)")
NUMERIC_REQUEST = re.compile(
    r"\b(how (?:many|much|far|fast|long)|compute|calculate|evaluate|work out)\b|"
    r"\b(what|find|determine|derive|estimate|report|give|predict|infer|express)\b[^?.!]{0,85}?"
    r"\b(speed|rate|flux|gain|change|difference|sum|product|ratio|fraction|fractional|transmission|"
    r"transmittance|power|energy|heat|resistance|stiffness|slope|density|mass|load|capacity|"
    r"uncertainty|standard error|volume|total|net|current|voltage|time|distance|period|frequency|"
    r"length|percent|value|concentration|quantity|temperature|storage|balance|conductance)\b",
    re.IGNORECASE,
)
PURE_PROBLEM = re.compile(r"(?:what is|compute|calculate|evaluate|check)\s+(.+?)[.?]?\s*$", re.IGNORECASE)


def _normalize_units(source: str) -> str:
    # Keep exponents attached to their units so they cannot become operands.
    source = re.sub(r"\^\s+", "^", source)
    source = re.sub(r"([ms])(?:²|\^2)", r"\g<1>2", source)
    source = re.sub(r"m(?:³|\^3)", "m3", source)
    return re.sub(
        r"\b(square|cubic)\s+(metres?|meters?|centimetres?|centimeters?|millimetres?|millimeters?)\b",
        lambda m: ALIASES[m[2]] + ("2" if m[1] == "square" else "3"),
        source,
    )


def _unit_value(source: str) -> Unit:
    parts = re.split(r"\s*(?:/|\bper\b)\s*", _normalize_units(source.strip()))
    if (
        len(parts) > 2
        or any(p and ALIASES.get(p, p) not in UNITS for p in parts)
        or (len(parts) == 2 and not all(parts))
    ):
        raise ValueError("unknown result unit")
    first = UNITS[ALIASES.get(parts[0], parts[0])]
    return _combine(first, UNITS[ALIASES.get(parts[1], parts[1])], -1) if len(parts) == 2 else first


# An expression can be dimensionally self-consistent yet solve a different
# problem. Use the explicitly requested quantity as a second, independent check.
# These are dimensions only. They cannot select a formula or supply an answer.
_TARGET_UNITS = {
    "force constant": "N/m", "spring constant": "N/m", "stiffness": "N/m",
    "voltage gain": "", "power ratio": "", "voltage ratio": "", "current ratio": "",
    "work": "J", "energy": "J", "power": "W", "force": "N", "speed": "m/s",
    "resistance": "ohm", "voltage": "V", "current": "A", "conductance": "S",
    "potential difference": "V", "wattage": "W", "heat": "J", "heat capacity": "J/K",
    "acceleration": "m/s2", "velocity": "m/s", "distance": "m", "length": "m",
    "travel time": "s", "time": "s", "area": "m2", "volume": "m3", "mass": "kg",
    "pressure": "Pa", "density": "kg/m3", "mass density": "kg/m3", "weight": "N",
    "specific volume": "m3/kg", "specific energy": "J/kg", "energy density": "J/m3",
    "mass rate": "kg/s", "mass flow rate": "kg/s", "volume flow rate": "m3/s",
    "current density": "A/m2", "period": "s",
    "pressure ratio": "", "density ratio": "", "mass ratio": "", "speed ratio": "",
}
# Prefer whole quantity names (voltage gain is dimensionless). "Current" can
# also modify a quantity, as in "current speed".
_TARGET = re.compile(
    r"\b(?:calculate|compute|determine|estimate|find|report|give|evaluate|work out|how much|"
    r"how many joules of|what(?: is|'s)?) "
    r"(?:(?:the|its|a|amount of|value of|net|total|average|mean|mechanical|electrical|effective|"
    r"current(?! density\b)|positive|negative|elastic|spring|kinetic|potential|resulting|bulk|dry|initial|final|"
    r"linear|applied|steady|constant|\w+'s) ){0,6}"
    r"(?P<derivative>rate of change of )?"
    r"(?P<quantity>" + "|".join(sorted(_TARGET_UNITS, key=len, reverse=True)) + r")\b(?! out\b)"
)


# A named numerator alone does not determine the result for rates or slopes.
_PER = re.compile(r" (?:change )?per (?:unit )?(?P<denominator>\w+)")
_DENOMINATORS = {
    "length": "m", "distance": "m", "extension": "m", "displacement": "m",
    "time": "s", "mass": "kg", "area": "m2", "volume": "m3", "current": "A", "voltage": "V",
}


def _normalized_request(question: str) -> str:
    return " ".join(question.casefold().replace("’", "'").split())


def _check_target(request: str, result: Unit) -> None:
    for match in _TARGET.finditer(request):
        name = match["quantity"]
        # Only the first six exponents represent physical dimensions. The
        # existing operand and requested-unit checks still verify exact scale.
        expected = _unit_value(_TARGET_UNITS[name])
        if match["derivative"]:
            expected = _combine(expected, UNITS["s"], -1)
        if ratio := _PER.match(request, match.end()):
            denominator = _DENOMINATORS.get(ratio["denominator"])
            if denominator is None:
                raise ValueError("unknown denominator in the requested quantity")
            expected = _combine(expected, UNITS[denominator], -1)
        if result[:6] != expected[:6]:
            raise ValueError("result dimensions incompatible with the requested quantity")


# Validate each explicit output unit, including requests followed by another
# sentence or a precision instruction. Preserve SI case (mA and MA differ).
_UNIT_INTRO = re.compile(
    r"(?:\bin\s+(?P<explicit>units?\s+of\s+)?(?:[(\[]\s*)?|(?P<bracket>[(\[])\s*(?!in\b))"
    r"(?=[a-zΩ%])", re.IGNORECASE,
)


def _check_requested_units(question: str, result: Unit) -> None:
    text = _normalize_units(question)
    for intro in _UNIT_INTRO.finditer(text):
        # A parenthesized note elsewhere in the prompt is not a unit request.
        # A bounded lookback also avoids repeatedly scanning the whole question.
        before = _normalized_request(text[max(0, intro.start() - 192):intro.start()].rstrip(" ("))
        after_target = any(m.end() == len(before) for m in _TARGET.finditer(before))
        if intro["bracket"] and not after_target:
            continue
        tail = text[intro.end():]
        unit = _OUTPUT_UNIT.match(tail)
        if unit:
            if _unit_value(unit["unit"]) != result:
                raise ValueError("reported unit differs from the explicitly requested unit")
        elif (intro["explicit"] or after_target or _UNIT_START.match(tail)
              or re.fullmatch(r"[\wΩ%/^²³]+[.?!]?", tail.strip())):
            # Reject unknown unit requests without treating an unrelated phrase
            # such as "change in velocity is ..." as an output specification.
            raise ValueError("unsupported requested unit")


@dataclass
class Term:
    number: Decimal
    unit: Unit | None


def _evaluate(question: str, expression: str) -> Term:
    if not 0 < len(question) <= 4096 or not 0 < len(expression) <= 128:
        raise ValueError("input outside limits")
    expr = expression.translate(TRANSLATION).strip()
    if not SAFE_EXPRESSION.fullmatch(expr) or expr.count("(") > 8:
        raise ValueError("unsupported arithmetic notation")
    normalized = _normalize_units(question.translate(TRANSLATION))
    pure = PURE_PROBLEM.fullmatch(normalized.strip())
    if pure and len(pure[1]) <= 128 and SAFE_EXPRESSION.fullmatch(pure[1]):
        # Add spaces around binary signs in compact arithmetic prompts while preserving unary signs.
        normalized = re.sub(r"(?<=[0-9)])([+-])(?=[0-9.(])", r" \1 ", pure[1])
    literals = Counter()
    evidence: dict[Decimal, set[Unit | None]] = defaultdict(set)
    for match in QUESTION_NUMBER.finditer(normalized):
        if len(match[0]) > 16:
            continue
        value = Decimal(match[0])
        literals[value] += 1
        suffix = QUESTION_UNIT.match(normalized, match.end())
        unit = None
        if suffix:
            unit = _unit_value(suffix["unit"])
        elif re.search(
            r"\b(?:trial|batch|id|station|run|sample|serial|channel)\s*#?\s*$",
            normalized[max(0, match.start() - 24) : match.start()],
            re.IGNORECASE,
        ):
            # A specimen number or trial identifier is not evidence for an operand.
            literals[value] -= 1
            continue
        evidence[value].add(unit)
    root = ast.parse(expr, mode="eval").body
    if sum(1 for _ in ast.walk(root)) > 39 or isinstance(root, (ast.Constant, ast.UnaryOp)):
        raise ValueError("expected a bounded calculation")
    used = Counter()

    def visit(node: ast.expr, level: int) -> Term:
        if level > 8:
            raise ValueError("expression too deep")
        if isinstance(node, ast.Constant) or (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, (ast.UAdd, ast.USub))
            and isinstance(node.operand, ast.Constant)
        ):
            text = ast.get_source_segment(expr, node) or ""
            if len(text) > 16 or not re.fullmatch(SIGNED, text):
                raise ValueError("unsupported number")
            value = Decimal(text)
            used[value] += 1
            if used[value] > literals[value]:
                raise ValueError("operand absent or reused beyond the question")
            units = evidence[value]
            return Term(value, next(iter(units)) if len(units) == 1 else None)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "sqrt"
            and len(node.args) == 1
            and not node.keywords
        ):
            arg = visit(node.args[0], level + 1)
            unit = (
                tuple(p // 2 for p in arg.unit)
                if arg.unit is not None and all(p % 2 == 0 for p in arg.unit)
                else None
            )
            return Term(arg.number.sqrt(), unit)
        if not isinstance(node, ast.BinOp) or not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            raise ValueError("unsupported operation")
        a, b = visit(node.left, level + 1), visit(node.right, level + 1)
        op = node.op
        if isinstance(op, (ast.Add, ast.Sub)):
            value = a.number + b.number if isinstance(op, ast.Add) else a.number - b.number
            unit = a.unit if a.unit == b.unit else None
        else:
            value = a.number * b.number if isinstance(op, ast.Mult) else a.number / b.number
            unit = (
                None
                if a.unit is None or b.unit is None
                else _combine(a.unit, b.unit, 1 if isinstance(op, ast.Mult) else -1)
            )
        if not value.is_finite() or abs(value) > Decimal("1e18"):
            raise ValueError("result outside limits")
        return Term(value, unit)

    return visit(root, 0)


def _formatted(value: Decimal) -> str:
    rounded = Decimal(format(value, ".8g"))
    text = format(rounded, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if not rounded else text


def complete_math(question: str, expression: str) -> str | None:
    """Compute an explicit operand-grounded expression. The caller remains responsible for law and units."""
    try:
        with localcontext() as context:
            context.prec = 40
            return _formatted(_evaluate(question, expression).number)
    except (ValueError, SyntaxError, DecimalException):
        return None


def check_math(question: str, answer: str) -> MathCheck:
    """Check one final equation only. Never supply a missing operation or rewrite the model's explanation."""
    output: MathCheck = {
        "raw_answer": answer,
        "answer": answer,
        "status": "unchecked",
        "reason": "no single supported terminal equation",
        "expression": None,
    }
    pure = PURE_PROBLEM.fullmatch(question.strip()) if len(question) <= 4096 else None
    explicit = bool(pure and SAFE_EXPRESSION.fullmatch(pure[1].translate(TRANSLATION)))
    if len(answer) > 2048 or len(question) > 4096:
        return output
    request = _normalized_request(question)
    if not (NUMERIC_REQUEST.search(question) or _TARGET.search(request) or explicit):
        return output
    symbols = list(re.finditer(r"[=~≈]", answer))
    if len(symbols) != 1:
        return output
    relation = symbols[0]
    before = answer[: relation.start()]
    # Parsing only a complete sentence or colon-delimited clause prevents accepting a valid
    # arithmetic suffix of a malformed formula. Earlier competing numbers make rewriting ambiguous.
    start = max((m.end() for m in re.finditer(r"[.!?](?=\s)|[:\n]", before)), default=0)
    if QUESTION_NUMBER.search(before[:start]) or re.search(r"[=~≈;_\x60<>]", before[:start]):
        return output
    expr = before[start:].strip()
    rhs = RHS.fullmatch(answer[relation.end() :])
    if not rhs or len(rhs["number"]) > 16:
        return output
    output["expression"] = expr
    try:
        with localcontext() as context:
            context.prec = 40
            term = _evaluate(question, expr)
            expected = _unit_value(rhs["unit"])
            _check_target(request, expected)
            _check_requested_units(question, expected)
            # Numeric-only prompts such as "Calculate (13 + 4) / 2" allow a dimensionless answer.
            # A natural-language problem with unknown units cannot establish compatibility.
            bare_match = (
                pure
                and explicit
                and pure[1].translate(TRANSLATION).replace(" ", "")
                == expr.translate(TRANSLATION).replace(" ", "")
            )
            if term.unit != expected and not (term.unit is None and bare_match and not rhs["unit"]):
                raise ValueError("unresolved or incompatible operand/result units")
            stated = Decimal(rhs["number"])
            rounded = (
                relation[0] in ("~", "≈")
                and term.number.quantize(
                    Decimal(1).scaleb(stated.as_tuple().exponent), rounding=ROUND_HALF_UP
                )
                == stated
            )
            if stated == term.number or rounded:
                output.update(
                    status="arithmetic_verified",
                    reason="numeric equality agrees at the stated precision; law not evaluated",
                )
                return output
            value = _formatted(term.number)
            lo = relation.end() + rhs.start("number")
            hi = relation.end() + rhs.end("number")
            symbol = "≈" if Decimal(value) != term.number else relation[0]
            corrected = (
                answer[: relation.start()] + symbol + answer[relation.end() : lo] + value + answer[hi:]
            )
            output.update(
                answer=corrected,
                status="arithmetic_corrected",
                reason="recomputed the stated expression; law not evaluated",
            )
    except (ValueError, SyntaxError, DecimalException) as exc:
        output["reason"] = str(exc) if isinstance(exc, ValueError) else "invalid arithmetic expression"
    return output
