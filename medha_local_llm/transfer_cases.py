"""Frozen regression cases and additional holdouts for the list and dialogue experiment."""
from __future__ import annotations

from medha_local_llm import instruction_data as old, nivo_numbers as prior
from medha_local_llm.nivo_pilot import FORMULAS, dialogue
from medha_local_llm.train import Conversation


def programs() -> dict[str, list[Conversation]]:
    # First wording and ordering reproduce the previous release's probe.py.
    groups: dict[str, list[Conversation]] = {"lists": [], "paraphrases": [], "threshold_first": []}
    for a in prior.UNSEEN:
        for sign, term, direction in (("<", "lower", "below"), (">", "higher", "above")):
            for verb, expr in (("count", "1"), ("sum", "x")):
                queries = (
                    f"Given xs, {verb} the values strictly {term} than {a}. I want a Python function solve(xs).",
                    f"Could you implement solve(xs) in Python? Please {verb} entries {direction} {a}, excluding ties.",
                    f"Use {a} as a cutoff. For items strictly {term} than it, compute the {verb}. Write Python solve(xs).",
                )
                for key, question in zip(groups, queries, strict=True):
                    answer = f"def solve(xs):\n    return sum({expr} for x in xs if x {sign} {a})\n"
                    groups[key].append(dialogue(question, answer))
    return groups


def equations() -> dict[str, list[Conversation]]:
    groups: dict[str, list[Conversation]] = {"direct": [], "reversed": []}
    values = prior.UNSEEN
    for i, a in enumerate(values):
        b = values[(i + 3) % len(values)]
        for name, left, u, right, v, letter, op, unit in FORMULAS:
            x, y = f"{left} = {a} {u}", f"{right} = {b} {v}"
            for order, pair in (("direct", (x, y)), ("reversed", (y, x))):
                prompt = f"Measurements: {pair[0]} and {pair[1]}. Substitute into the {name} equation without evaluating."
                groups[order].append(dialogue(prompt, f"{letter} = ({a} {op} {b}) {unit}"))
    return groups


def previous_dialogues() -> list[Conversation]:
    # Reproduce the 66 generated-history checks from the parent draft.
    rows = []
    for slot, choices in old.SLOTS.items():
        for i, a in enumerate(choices):
            b = choices[i - 1]
            for when, answer in (("first", a), ("current", b)):
                rows.append(dialogue(f"I decided on {a} for my {slot}.", "Understood.",
                                     f"Make that {b} instead.", "Updated.",
                                     f"Tell me my {when} {slot} again.", answer))
    for i, a in enumerate(prior.UNSEEN):
        b = prior.UNSEEN[(i + 4) % len(prior.UNSEEN)]
        for when, value in (("initial", a), ("updated", b)):
            rows.append(dialogue(f"The meter reads {a} V.", "Understood.", f"Correction, it reads {b} V.",
                                 "Updated.", f"Give me the {when} voltage.", f"{value} V"))
    return rows
