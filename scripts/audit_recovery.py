"""Synthetic transfer checks for the recovery checkpoint. No generated program is executed."""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

import torch

from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_pilot import dialogue, serialize
from medha_local_llm.nivo_transfer import digest
from medha_local_llm.train import Conversation
from scripts.audit_depth import play_batch


def ordering() -> dict[str, list[Conversation]]:
    """Counterbalance direction. The oracle uses latent ranks, never the inference solver."""
    rng = random.Random(2093)
    groups: dict[str, list[Conversation]] = {}
    for forward, reverse in (
        ("taller than", "shorter than"),
        ("older than", "younger than"),
        ("heavier than", "lighter than"),
        ("before", "after"),
        ("to the left of", "to the right of"),
        ("more expensive than", "cheaper than"),
    ):
        for depth in (2, 3, 4):
            group = groups.setdefault(f"order_{depth}", [])
            for direction in (False, True):
                names = rng.sample(["Orin", "Petra", "Luz", "Dev", "Rumi", "Theo", "Vera", "Suki"], 7)
                facts = []
                for i in [*range(depth), 5]:
                    a, b = names[i : i + 2]
                    if rng.randrange(2):
                        facts.append(f"{a} is {forward} {b}.")
                    else:
                        facts.append(f"{b} is {reverse} {a}.")
                rng.shuffle(facts)
                relation = (forward, reverse)[direction]
                for i, j in ((0, depth), (depth, 0), (depth, 5)):
                    answer = "Unknown" if j == 5 else ("Yes" if (i > j) == direction else "No")
                    question = f"Is {names[i]} {relation} {names[j]}?"
                    group.append(dialogue(" ".join([*facts, question]), answer))
    return groups


def checks() -> dict[str, list[Conversation]]:
    groups = ordering()
    rng = random.Random(781)
    pairs = (
        [(10**i - 1, 1) for i in (3, 6, 9, 12)]
        + [(10**i, 1) for i in (2, 5, 8, 11)]
        + [(rng.randrange(100, 10**8), rng.randrange(100, 10**8)) for _ in range(16)]
    )
    groups["column_math"] = [
        dialogue(f"{x} {op} {y}", str(answer))
        for a, b in pairs
        for x, y in ((a, b), (b, a))
        for op, answer in (("+", x + y), ("-", x - y))
    ]
    groups["syllogisms"] = [
        dialogue(f"Every {a} is a {b}. Every {b} is a {c}. Is every {a} a {c}?", "Yes")
        for a, b, c in (
            ("finch", "bird", "vertebrate"),
            ("rose", "plant", "living thing"),
            ("square", "rectangle", "polygon"),
            ("car", "vehicle", "machine"),
        )
    ]
    groups["simple_sums"] = [
        dialogue(f"Calculate {a} plus {b}. Give just the answer.", str(a + b))
        for a, b in ((17, 23), (58, 24), (77, 31), (82, 29))
    ]
    groups["new_preferences"] = [
        dialogue(f"I picked {a} for my {slot}.", "Understood.", f"Use {b} instead.", "Updated.", q, answer)
        for slot, a, b in (
            ("color", "indigo", "azure"),
            ("name", "Oren", "Flora"),
            ("color", "salmon", "ochre"),
            ("name", "Teo", "Juniper"),
        )
        for a, b in ((a, b), (b, a))
        for q, answer in ((f"Which {slot} was my first choice?", a), (f"What is my latest {slot} now?", b))
    ]
    groups["new_programs"] = [
        dialogue(
            f"For solve(xs) in Python, take a threshold of {n}. Find the {op} of values strictly {word} it.",
            f"def solve(xs):\n    return sum({expr} for x in xs if x {sign} {n})\n",
        )
        for n in (16, 21, 34, 46, 57, 64, 68, 79, 83, 92)
        for op, expr in (("count", "1"), ("sum", "x"))
        for word, sign in (("above", ">"), ("below", "<"))
    ]
    return groups


def evaluate(path: Path) -> dict:
    net, tok = load_checkpoint(path, "cpu")
    groups = checks()
    predictions = iter(play_batch(net, tok, [row for rows in groups.values() for row in rows]))
    report = {}
    for label, rows in groups.items():
        scores = [next(predictions) for _ in rows]
        report[label] = {
            "sha256": hashlib.sha256(serialize(rows)).hexdigest(),
            "total": len(rows),
            "all": sum(a for a, _, _ in scores),
            "last": sum(b for _, b, _ in scores),
        }
        if label == "new_programs":
            report[label]["matching_ast"] = sum(c for _, _, c in scores)
    return {"sha256": digest(path), "groups": report}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps([evaluate(Path(p)) for p in sys.argv[1:]], indent=2))
