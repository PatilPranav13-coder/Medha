"""Project-authored curricula and deterministic splits. No downloaded examples."""

from __future__ import annotations

import hashlib
import itertools
import json
import random

from medha_local_llm.nivo_pilot import dialogue
from medha_local_llm.phase1 import BASE, LIMIT, digit_pair

Samples = list[tuple[list[int], int]]


def primitives() -> Samples:
    return [(digit_pair(a, b), a * b) for a in range(10) for b in range(10)]


def conditions(count: int, split: str) -> Samples:
    """Assign all polarity variants of a context to the same split."""
    if split not in {"train", "validation", "test"} or not 1 <= count <= LIMIT:
        raise ValueError("Unknown split or number of facts.")
    examples = []
    for context in itertools.product(range(8), repeat=count):
        # Each element represents (subject equality, property equality, negation).
        # Contradictions are out of scope and must fail verification.
        truth = {v & 1 for v in context if v >= 6}
        if len(truth) > 1:
            continue
        bucket = int.from_bytes(hashlib.sha256(bytes(context)).digest()[:2], "big") % 10
        group = "train" if count < 3 or bucket >= 2 else ("test" if bucket else "validation")
        if group != split:
            continue
        prefix = []
        for v in context:
            prefix.extend([21 + (v >> 2), 23 + ((v >> 1) & 1), 25 + (v & 1)])
        for neg in (0, 1):
            label = 2 if not truth else int(neg not in truth)
            examples.append((prefix + [27 + neg, 29], BASE + label))
    return examples


def fingerprint(rows) -> str:
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def questions(split: str):
    """Surface forms for the smoke fixture and separate answer checks."""
    i = ("train", "validation", "test").index(split)
    names = ("Nelson Alta Bruno Katia Zeke Gray June Oscar", "Aldo Orla Mehmet Uma", "Niko Bria Kiran Imogen")[
        i
    ].split()
    properties = ("honest cold brave ready safe", "joyful punctual quiet", "alert curious cheerful")[i].split()
    rows = {
        "facts": [],
        "negated": [],
        "irrelevant": [],
        "multiply": [],
        "groups": [],
        "two_step": [],
        "division": [],
        "equations": [],
    }
    for j, name in enumerate(names):
        other = names[(j + 1) % len(names)]
        for attr in properties:
            for who, neg, label in ((name, "", "Yes"), (name, "not ", "No"), (other, "", "Unknown")):
                fact = f"{who} is {neg}{attr}."
                rows["facts"].append(dialogue(f"{fact} Is {name} {attr}?", label))
                opposite = {"Yes": "No", "No": "Yes", "Unknown": "Unknown"}[label]
                rows["negated"].append(dialogue(f"{fact} Is {name} not {attr}?", opposite))
                rows["irrelevant"].append(
                    dialogue(
                        f"{other} is helpful. {fact} {name} is polite. Can you tell whether {name} is {attr}?", label
                    )
                )
    rng = random.Random(641 + i)
    for j, a in enumerate(range(12 + 30 * i, 36 + 30 * i)):
        b = rng.randrange(12, 79)
        more = rng.randrange(1, 60)
        rows["multiply"].append(dialogue(f"Compute {a} × {b}.", str(a * b)))
        rows["groups"].append(dialogue(f"Each of the {a} bins holds {b} bolts. How many bolts in total?", str(a * b)))
        rows["two_step"].append(
            dialogue(
                f"{a} trays hold {b} cups each. Add {more} more cups. How many cups altogether?", str(a * b + more)
            )
        )
        rows["division"].append(dialogue(f"Calculate {a * b} divided by {a}.", str(b)))
        sign = -1 if j % 2 else 1
        offset = more if sign == 1 else a * b + more
        rows["equations"].append(dialogue(f"Solve for x: {a}x + {offset} = {a * sign * b + offset}", str(sign * b)))
    return rows


def reader_data() -> list[tuple[str, int]]:
    """Learn the operation and division direction. Class zero declines the task."""
    rows = []
    for container, item in (
        ("cartons", "tiles"),
        ("crates", "pears"),
        ("pockets", "coins"),
        ("bags", "marbles"),
        ("parcels", "pens"),
        ("boxes", "sticks"),
        ("racks", "books"),
        ("rows", "chairs"),
    ):
        for label, phrases in enumerate(
            (
                (
                    "I own 42 {c} and 7 {i}.",
                    "Do 7 {i} belong in these 42 {c}?",
                    "Sort 42 and 7.",
                    "Repeat 42 then 7.",
                    "Which is larger, 7 or 42?",
                    "I have 7 {c}. Now I have 42. How many {c} did I gain?",
                    "7 {c} each had 42 {i}. Is that right?",
                    "Can 42 {i} fill 7 {c}?",
                    "My reading was 42. Change it to 7.",
                ),
                (
                    "What is the product when multiplying 7 by 42?",
                    "Give the product of 7 and 42.",
                    "Multiply 7 by 42.",
                    "I ordered 7 {c} of 42 {i} each. How many {i} are there?",
                    "7 {c} have 42 {i} apiece. Count the {i}.",
                    "I need 7 {c} with 42 {i} per container. How many {i} in all?",
                    "We packed 7 {c} of 42 {i}. How many {i} total?",
                    "The price is 42 dollars per item. How much for 7 items?",
                    "A ticket costs 7 dollars. How much do 42 tickets cost?",
                    "There are 7 {c} holding 42 {i} each. Find the total.",
                    "Each pack contains 7 {i}. What is the total for 42 packs?",
                ),
                (
                    "Please divide 42 by 7.",
                    "Find the quotient of 42 and 7.",
                    "Split 42 {i} equally among 7 people. How many per person?",
                    "Share 42 {i} evenly between 7 {c}. How many in each?",
                    "42 {i} go into groups of 7. How many groups?",
                    "Pack 42 {i} into 7 equal groups. How many in a group?",
                ),
                (
                    "How many groups of 7 are in 42?",
                    "How many teams of 7 can be made from 42 players?",
                    "How many {c} of 7 {i} fit into 42 {i}?",
                    "How often does 7 go into 42?",
                    "With 7 {i} per bag, how many bags for 42 {i}?",
                ),
            )
        ):
            for text in phrases:
                for prefix in ("", "Math question. ", "Please help. "):
                    rows.append((prefix + text.format(c=container, i=item), label))
    return list(dict.fromkeys(rows))
