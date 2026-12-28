"""Balanced programming, engineering and conversation continuation for the decimal pilot."""
from __future__ import annotations

import hashlib
import re

from medha_local_llm import instruction_data as old, nivo_numbers as prior, train
from medha_local_llm import remember, transfer_cases
from medha_local_llm.nivo_pilot import FORMULAS, dialogue, serialize
from medha_local_llm.train import Conversation
from scripts.audit_nivo_instructions import challenge


def lists(values: tuple[int, ...]) -> list[Conversation]:
    """Pair both comparison directions and all operations at every cutoff."""
    rows = []
    for a in values:
        for sign, term, plain, short in ((">", "higher", "greater", "above"), ("<", "lower", "less", "below")):
            cond = f"for x in xs if x {sign} {a}"
            for op, expression in (("sum", f"sum(x {cond})"), ("count", f"sum(1 {cond})"),
                                   ("keep", f"[x {cond}]"), ("square", f"[x * x {cond}]")):
                answer = f"def solve(xs):\n    return {expression}\n"
                if op in ("sum", "count"):
                    for prompt in (
                        f"With {a} as the limit, calculate the {op} of entries strictly {term} than it. Code solve(xs).",
                        f"Given a cutoff of {a}, find the {op} for values {term} than the cutoff. Define Python solve(xs).",
                        f"Implement solve(xs) to compute the {op} of items {short} {a} in Python.",
                    ):
                        rows.append(dialogue(prompt, answer))
                for prompt in (
                    f"Write Python solve(xs) to {op} the numbers strictly {term} than {a}.",
                    f"Given xs, {op} items {term} than {a}. Provide Python code for solve(xs).",
                    f"Please {op} the values strictly {plain} than {a}. I need a Python function solve(xs).",
                    f"Implement solve(xs) in Python. The goal is to {op} entries {short} {a}.",
                    f"Python task: {op} the values strictly {term} than {a}. Give the definition of solve(xs).",
                    f"Define solve(xs) in Python. For numbers {term} than {a}, {op} the matching items.",
                    f"Use the threshold {a}. In Python solve(xs), {op} values strictly {term} than this limit.",
                    f"Given a list, {op} entries strictly {short} {a}. I want a Python function solve(xs).",
                ):
                    rows.append(dialogue(prompt, answer))
    return rows


def substitutions(values: tuple[int, ...]) -> list[Conversation]:
    """Mirror each measurement pair. The left operand always follows the physical law."""
    rows = []
    for i, a in enumerate(values):
        for j, step in enumerate((1, 5, 13, 22, 35, 46, 53, 65)):
            b = values[(i + step) % len(values)]
            for name, left, u, right, v, symbol, op, unit in FORMULAS:
                lhs, rhs = f"{left} = {a} {u}", f"{right} = {b} {v}"
                answer = f"{symbol} = ({a} {op} {b}) {unit}"
                for x, y in ((lhs, rhs), (rhs, lhs)):
                    prompts = (
                        f"Show the unevaluated {name} equation for {x} and {y}.",
                        f"Write the {name} expression using {x}, then {y}. No calculation.",
                        f"Give the unsolved {name} expression with {x} and {y}.",
                        f"Measurements are {x}, {y}. Set up the {name} equation.",
                        f"Given {x} and {y}, show the unsolved formula for {name}.",
                        f"Substitute into {name} for {x} and {y}. Do not simplify.",
                        f"Set up {name} using {x} then {y}. Leave the result unevaluated.",
                        f"Please show the formula for {name} if {x} and {y}.",
                    )
                    rows.append(dialogue(prompts[j], answer))
    return rows


def datasets() -> tuple[list[Conversation], list[Conversation]]:
    # Replay a deterministic fraction of both prior curricula. No generated answers,
    # private transcripts or downloaded datasets are added to the training examples.
    base, valid = old.datasets()
    focused, _ = old.datasets(refine=True)
    replay = [row for group, cutoff in ((base, 54), (focused, 86)) for row in group
              if hashlib.sha256(serialize([row])).digest()[2] < cutoff]
    values = tuple(n for n in prior.VALUES if n not in prior.ORIGINAL)
    rows = replay + lists(values) + substitutions(values)
    for builder in (remember.conversations, remember.tutoring):
        rows.extend(old.flatten(builder("train")))
        valid.extend(old.flatten(builder("validation")))
    rows = train.distinct_chats(rows)
    validate(rows, valid)
    return rows, valid


def validate(rows: list[Conversation], valid: list[Conversation]) -> None:
    old.validate(rows, valid)
    held = old.flatten(transfer_cases.programs()) + old.flatten(transfer_cases.equations())
    held += transfer_cases.previous_dialogues()
    held += old.flatten(remember.conversations("test")) + old.flatten(remember.conversations("new_names")) + old.flatten(remember.tutoring("test"))
    held += [row for groups in challenge().values() for row in old.flatten(groups)]
    keys = {train.prompt_key(row) for row in rows + valid}
    if any(train.prompt_key(r) in keys for r in held):
        raise ValueError("A held-out prompt entered the continuation.")
    train.check_splits(rows + valid, held)
    templates = {re.sub(r"\d+", "#", r[0]["content"]) for r in held if len(r) == 2}
    if any(re.sub(r"\d+", "#", row[0]["content"]) in templates for row in rows + valid):
        raise ValueError("A reserved instruction template was reused.")


def complete_turns(chats: list[Conversation]) -> list[Conversation]:
    """Supervise a stop after each reply without adding EOS inside the history."""
    return train.distinct_chats([row[:end] for row in chats for end in range(2, len(row) + 1, 2)])


def dialogue_datasets() -> tuple[list[Conversation], list[Conversation]]:
    rows, valid = datasets()
    # Keep all localized examples. Rehearse code and measurement tasks to
    # constrain forgetting. Sampling by digest makes order and selection stable.
    single = [r for r in rows if len(r) == 2 and hashlib.sha256(serialize([r])).digest()[3] < 85]
    practice = [r for r in rows if len(r) > 2] + remember.additional_practice()
    practice.extend(old.topics("train"))
    for slot, choices in old.SLOTS.items():
        for i, a in enumerate(choices):
            for offset in range(1, len(choices) - 2):
                b = choices[(i + offset) % len(choices)]
                for when, target in (("first", a), ("current", b)):
                    practice.append(dialogue(f"I chose {a} for my {slot}.", "Understood.",
                                             f"I prefer {b} now.", "Updated.",
                                             f"Repeat my {when} {slot}.", target))
    result = complete_turns(single + practice)
    validate(result, valid)
    return result, valid
