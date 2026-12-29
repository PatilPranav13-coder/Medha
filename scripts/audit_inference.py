"""Offline generated-history checks for deduction and conversational transfer."""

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
from scripts.audit_recovery import checks


def original() -> dict[str, list[Conversation]]:
    """Reproduce the previous release's transfer_check.py and syllogisms."""
    groups = {"preference": [], "if_sentence": [], "syllogisms": checks()["syllogisms"]}
    for topic, a, b in (
        ("color", "teal", "amber"),
        ("name", "Jules", "Robin"),
        ("day", "Thursday", "Tuesday"),
        ("city", "Kyoto", "Lisbon"),
    ):
        for q, y in (
            (f"Which {topic} did I originally want?", a),
            (f"Tell me the {topic} I settled on in the end.", b),
            (f"Before I changed it, what was my {topic}?", a),
            (f"Can you remind me of my latest {topic}?", b),
        ):
            groups["preference"].append(
                dialogue(
                    f"I decided on {a} for my {topic}.", "Understood.", f"Make that {b} instead.", "Updated.", q, y
                )
            )
    for relation in ("heavier than", "taller than", "older than", "before", "cheaper than", "to the left of"):
        for a, b, y in (("Rani", "Ida", "Yes"), ("Ida", "Rani", "No")):
            prompt = f"If Rani is {relation} Sol and Sol is {relation} Ida, is {a} {relation} {b}?"
            groups["if_sentence"].append(dialogue(prompt, y))
    return groups


def transfer() -> dict[str, list[Conversation]]:
    rng = random.Random(617)
    groups = {"categories": [], "conditionals": [], "membership": [], "casual": [], "new_phrasing": []}
    for depth in (2, 3, 5):
        for _ in range(4):
            terms = rng.sample(["dax", "wug", "fep", "zib", "lut", "kiv", "jop", "mur", "tev", "pov"], 8)
            start, end, other = terms[0], terms[depth], terms[-1]
            facts = [f"Every {x} is a {y}" for x, y in zip(terms[:depth], terms[1 : depth + 1], strict=True)]
            facts.append(f"Every {other} is a {end}")
            rng.shuffle(facts)
            prefix = ". ".join(facts)
            for x, y, answer in ((start, end, "Yes"), (end, start, "Unknown"), (start, other, "Unknown")):
                groups["categories"].append(dialogue(f"{prefix}. Is every {x} a {y}?", answer))
            # Explicit individual examples avoid assuming that all categories are populated.
            prefix += f". No {end} is a {terms[-2]}. Nyla is a {start}."
            for target, answer in ((end, "Yes"), (terms[-2], "No"), (other, "Unknown")):
                groups["membership"].append(dialogue(f"{prefix} Is Nyla a {target}?", answer))
        for up, down in (
            ("older than", "younger than"),
            ("before", "after"),
            ("heavier than", "lighter than"),
            ("taller than", "shorter than"),
        ):
            names = rng.sample(["Leif", "Iona", "Ana", "Fern", "Bea", "Nell", "Hugo", "Pax"], 8)
            facts = []
            for i in [*range(depth), 6]:
                a, b = names[i : i + 2]
                facts.append(f"{a} is {up} {b}" if rng.randrange(2) else f"{b} is {down} {a}")
            rng.shuffle(facts)
            prefix = " and ".join(facts)
            for i, j, target in ((0, depth, "Yes"), (depth, 0, "No"), (depth, 6, "Unknown")):
                groups["conditionals"].append(
                    dialogue(f"Suppose {prefix}, then is {names[i]} {up} {names[j]}?", target)
                )
    for key, left, right in (
        ("city", "Bergen", "Quito"),
        ("color", "cobalt", "mauve"),
        ("drink", "cocoa", "matcha"),
        ("sport", "tennis", "rowing"),
    ):
        for a, b in ((left, right), (right, left)):
            for q, ans in (
                (f"Hey, what was my {key} before the switch?", a),
                (f"So which {key} did I end up choosing?", b),
                (f"What was the very first {key} I went with?", a),
                (f"What's my {key} these days?", b),
            ):
                groups["casual"].append(
                    dialogue(
                        f"I decided on {a} for my {key}.", "Understood.", f"Make that {b} instead.", "Updated.", q, ans
                    )
                )
            for q, ans in ((f"Wait, which {key} did I choose first?", a), (f"What's the latest {key} I picked?", b)):
                groups["new_phrasing"].append(
                    dialogue(
                        f"Hey, my {key} is {a}.", "Understood.", f"Actually, let's go with {b} now.", "Updated.", q, ans
                    )
                )
    return groups


def rules() -> dict[str, list[Conversation]]:
    rows = []
    for a, b, c in (
        ("the sky", "the path", "the gate"),
        ("the fuse", "the motor", "the fan"),
        ("Ren", "Tia", "Lu"),
        ("the flag", "the bridge", "the ship"),
    ):
        # Unfamiliar state labels prevent answering based on world knowledge.
        prefix = f"If {b} is glip then {c} is zor. If {a} is tral, then {b} is glip. "
        for given, question, answer in (
            (f"{a} is tral", f"{c} zor", "Yes"),
            (f"{c} is not zor", f"{a} tral", "No"),
            (f"{c} is zor", f"{a} tral", "Unknown"),
            (f"{a} is not tral", f"{c} zor", "Unknown"),
            (f"{b} is glip", f"{c} zor", "Yes"),
            (f"{b} is not glip", f"{a} tral", "No"),
        ):
            rows.append(dialogue(f"{prefix}{given}. Is {question}?", answer))
    return {"implications": rows}


def evaluate(path: Path) -> dict:
    net, tok = load_checkpoint(path, "cpu")
    groups = {**original(), **transfer(), **rules()}
    rows = [row for group in groups.values() for row in group]
    results = iter(play_batch(net, tok, rows))
    report = {}
    for label, group in groups.items():
        scores = [next(results) for _ in group]
        report[label] = {
            "sha256": hashlib.sha256(serialize(group)).hexdigest(),
            "total": len(group),
            "all": sum(a for a, _, _ in scores),
            "last": sum(b for _, b, _ in scores),
            "max_prompt": max(len(tok.encode_chat(r[:-1], add_assistant_prompt=True)) for r in group),
        }
    return {"sha256": digest(path), "groups": report}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps([evaluate(Path(p)) for p in sys.argv[1:]], indent=2))
