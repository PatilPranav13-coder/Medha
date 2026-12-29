"""Steady DC magnitudes for one ideal resistor, shared by chat and reviewed Lab runs."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

NAME = "DC resistor calculator"
VERSION = "dc-resistor-v2"
ASSUMPTION = "One ideal ohmic resistor at steady DC, using positive magnitudes."
UNITS = {"voltage": "V", "current": "A", "resistance": "Ω", "power": "W"}
_SYMBOLS = {"V": "voltage", "I": "current", "R": "resistance", "P": "power"}
_BASE = {"V": "voltage", "A": "current", "Ω": "resistance", "W": "power"}
_WORDS = {"volt": "voltage", "amp": "current", "ampere": "current", "ohm": "resistance", "watt": "power"}
_PREFIX = {"": 1., "n": 1e-9, "u": 1e-6, "µ": 1e-6, "μ": 1e-6, "m": 1e-3, "k": 1e3, "M": 1e6}
_WORD_PREFIX = {"": "", "nano": "n", "micro": "u", "milli": "m", "kilo": "k", "mega": "M"}
_NUMBER = r"[+−-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
_MEASURE = re.compile(
    rf"(?<![\w.])(?P<number>{_NUMBER})\s*(?:(?P<prefix>[nuµμmkM]?)(?P<symbol>[VAΩW])"
    r"|(?i:(?P<ohms>megohm|kilohm)s?|(?P<wordprefix>nano|micro|milli|kilo|mega)?(?P<word>ampere|amp|ohm|volt|watt)s?))(?!\w)"
)
_TARGET = re.compile(
    r"\b(?i:find|calculate|compute|determine|solve for|what(?: is|'s)|how much)\s+"
    r"(?i:(?:the\s+)?(?:voltage drop|voltage|current|resistance|power))\b"
    r"|\b(?i:find|calculate|compute|determine|solve for)\s+[VIRP]\b"
    r"|\b(?i:what\s+voltage)(?=\s+(?:in\b|drives\b))"
)
_OUTPUT_UNIT = re.compile(r"\s+(?i:in)\s+(?:[VAΩW]|(?i:volts?|amperes?|amps?|ohms?|watts?))\b")
_GIVENS = re.compile(
    r"(?:given |with |for |if |using |through |across |in )?(?:an? (?:ideal )?(?:dc )?resistor (?:has |with )?)?"
    r"(?:an? )?@(?: resistor)?(?: and | at | with | carrying | carries | draws | dissipates | across | through |, ?| )"
    r"(?:an? )?@(?: resistor)?", re.I
)
_LABEL = re.compile(r"(?i:\b(?:an? |the )?(voltage|current|resistance|power)\s*(?:of\s+|is\s+|=\s*))$"
                    r"|\b([VIRP])\s*=\s*$")
HELP = ("I need two different positive measurements for one ideal DC resistor. "
        "Give each value with its unit and ask for one unknown, for example: "
        "“12 ohms and 2 amperes. Find voltage.”")


def measurement(text: str) -> tuple[str, float]:
    match = _MEASURE.fullmatch(text.strip())
    if not match:
        raise ValueError(HELP)
    if match["symbol"]:
        quantity, prefix = _BASE[match["symbol"]], match["prefix"]
    elif match["ohms"]:
        quantity, prefix = "resistance", "M" if match["ohms"].lower() == "megohm" else "k"
    else:
        quantity = _WORDS[match["word"].lower()]
        prefix = _WORD_PREFIX[(match["wordprefix"] or "").lower()]
    value = float(match["number"].replace("−", "-")) * _PREFIX[prefix]
    # Bound the SI inputs before products, squares or reciprocals are formed.
    if not 1e-15 <= value <= 1e15:
        raise ValueError("Give positive magnitudes from 1e-15 to 1e15 in base SI units.")
    return quantity, value


@dataclass(frozen=True)
class Solution:
    values: dict[str, float]
    steps: list[str]
    checks: list[str]
    supplied: frozenset[str]


def solve(first: str, second: str) -> Solution:
    given = dict(measurement(value) for value in (first, second))
    if len(given) != 2:
        raise ValueError(HELP)
    v, i, r, p = (given.get(key) for key in UNITS)
    steps = []
    # Recover voltage and current first. Each subsequent equation uses known SI values.
    if v is None:
        if i is not None and r is not None:
            v = i * r
            steps.append(f"V = I × R = {i:.8g} A × {r:.8g} Ω = {v:.8g} V")
        elif i is not None and p is not None:
            v = p / i
            steps.append(f"V = P / I = {p:.8g} W / {i:.8g} A = {v:.8g} V")
        else:
            assert p is not None and r is not None
            v = math.sqrt(p * r)
            steps.append(f"V = √(P × R) = √({p:.8g} W × {r:.8g} Ω) = {v:.8g} V")
    if i is None:
        if r is not None:
            i = v / r
            steps.append(f"I = V / R = {v:.8g} V / {r:.8g} Ω = {i:.8g} A")
        else:
            assert p is not None
            i = p / v
            steps.append(f"I = P / V = {p:.8g} W / {v:.8g} V = {i:.8g} A")
    if r is None:
        r = v / i
        steps.append(f"R = V / I = {v:.8g} V / {i:.8g} A = {r:.8g} Ω")
    if p is None:
        p = v * i
        steps.append(f"P = V × I = {v:.8g} V × {i:.8g} A = {p:.8g} W")
    if not (math.isclose(v, i * r, rel_tol=1e-12) and math.isclose(p, i**2 * r, rel_tol=1e-12)):
        raise ValueError("The values failed the equation check.")
    return Solution(dict(voltage=v, current=i, resistance=r, power=p), steps, [
        f"I × R = {i * r:.8g} V agrees with V = {v:.8g} V",
        f"I² × R = {i**2 * r:.8g} W agrees with P = {p:.8g} W",
    ], frozenset(given))


def _input_pair(clause: str, target: str) -> tuple[str, str] | None:
    matches = list(_MEASURE.finditer(clause))
    if len(matches) != 2 or "@" in clause:
        return None
    shape = ""
    quantities = []
    end = 0
    for item in matches:
        quantity, _ = measurement(item[0])
        quantities.append(quantity)
        connector = clause[end:item.start()]
        label = _LABEL.search(connector)
        if label:
            declared = label[1].lower() if label[1] else _SYMBOLS[label[2]]
            if declared != quantity:
                return None
            connector = connector[:label.start()]
        if re.search(r"\b(?:carrying|carries|draws)\s*$", connector, re.I) and quantity != "current":
            return None
        if re.search(r"\bdissipates\s*$", connector, re.I) and quantity != "power":
            return None
        if re.match(r"\s+resistor\b", clause[item.end():], re.I) and quantity != "resistance":
            return None
        shape += connector + "@"
        end = item.end()
    shape = (shape + clause[end:]).lower()
    # These verbs imply specific roles. Never infer those roles just from
    # the order of the two numbers, or apply them to an arbitrary device.
    if re.fullmatch(r"(?:a )?@ resistor sees @", shape):
        if quantities != ["resistance", "voltage"]:
            return None
    elif re.fullmatch(r"(?:a )?(?:resistor|heater) draws @ at @", shape):
        if quantities != ["current", "voltage"] or target != "resistance":
            return None
    elif re.fullmatch(r"drives @ through (?:a )?@(?: resistor)?", shape):
        if quantities != ["current", "resistance"] or target != "voltage":
            return None
    elif not _GIVENS.fullmatch(shape):
        return None
    return matches[0][0], matches[1][0]


def chat_answer(prompt: str) -> str | None:
    """Interpret only a complete, self-contained calculation. Never execute prose."""
    if len(prompt) > 600 or re.search(
        r"\b(?:file|document|attachment|notebook|datasheet|paper|source|previous|earlier)s?\b", prompt, re.I
    ):
        return None
    request = _TARGET.search(prompt)
    if not request or not _MEASURE.search(prompt):
        return None
    label = request[0].split()[-1]
    target = _SYMBOLS.get(label, "voltage" if label.lower() == "drop" else label.lower())
    # Require the question at one end and account for every other character.
    # This prevents applying a single-resistor equation to a qualified circuit.
    # Do not strip a leading decimal point from a measurement such as .25 A.
    before = prompt[:request.start()].strip().rstrip(" \t\r\n,.?!:;")
    end = request.end()
    # Chat reports base SI units. Never silently accept a different unit
    # or strip an unsupported prefix such as the m in mA.
    unit = _OUTPUT_UNIT.match(prompt, end)
    if unit:
        label = unit[0].split()[-1]
        quantity = _BASE.get(label) or _WORDS.get(label.lower().removesuffix("s"))
        if quantity != target:
            return HELP
        end = unit.end()
    after = prompt[end:].strip().lstrip(" \t\r\n,?:;").rstrip(" \t\r\n,.?!:;")
    if before and after:
        return HELP
    givens = re.sub(r"\s+", " ", before or after)
    try:
        pair = _input_pair(givens, target)
        if pair is None:
            return HELP
        result = solve(*pair)
        if target in result.supplied:
            return "That quantity was supplied. Ask for one of the two unknown quantities."
    except ValueError as exc:
        return str(exc)
    headline = f"{target.capitalize()} = {result.values[target]:.8g} {UNITS[target]}."
    return "\n\n".join([headline, ASSUMPTION, *result.steps, "Check: " + ". ".join(result.checks) + "."])
