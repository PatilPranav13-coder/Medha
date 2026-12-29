"""Controlled label and length variations for the native two-observation experiment."""
from __future__ import annotations

import random
import string
from dataclasses import replace

from medha_local_llm.preferences import Pair

VERSION = "medha-binding-variation-v1"
ARMS = ("fixed", "varied")
FAMILIAR = ("Aster", "Birch", "Cedar", "Dune", "Elder", "Fern", "Grove", "Hill")
TRANSFER = ("Linen", "Silk", "Nylon", "Cotton", "Wool", "Velvet", "Flax", "Rayon")
SHORT = tuple("JKLMNOPQ")
# Each pair deliberately shares a suffix to probe last-letter shortcuts.
SHARED_ENDINGS = ("Rack", "Pack", "Leaf", "Reef", "Bend", "Send", "Test", "Rest")
RESERVED = frozenset(FAMILIAR + TRANSFER + SHORT + SHARED_ENDINGS)


def transform(row: Pair, names: dict[str, str], introduction: str) -> Pair:
    """Rename references together, never adding target or answer information."""
    evidence = row.evidence
    if evidence is None or not introduction.strip() or "\n" in introduction or "[" in introduction:
        raise ValueError("Expected a single introduction and checked observations.")
    if set(names) != set(FAMILIAR) or len(set(names.values())) != len(FAMILIAR):
        raise ValueError("Renaming must be a bijection.")
    if any(not n.isascii() or not n.isalpha() or len(n) > 24 for n in names.values()):
        raise ValueError("Expected sample labels.")
    revised = replace(evidence, target=names[evidence.target],
                      readings=tuple((names[n], v) for n, v in evidence.readings))
    if revised.answer() != evidence.answer():
        raise ValueError("An evidence augmentation must preserve the original answer.")
    turn = {"role": "user", "content": introduction + "\n" + revised.table()}
    return replace(row, evidence=revised, prompt=[*row.prompt[:-1], turn])


def vary_training(rows: list[Pair], seed: int) -> list[Pair]:
    """Produce one example per input in the original order. Neither targets nor labels choose the changes."""
    rng = random.Random(seed)
    result = []
    for row in rows:
        if row.split != "train":
            raise ValueError("Training augmentation cannot consume validation or test rows.")
        names = dict(zip(FAMILIAR, FAMILIAR, strict=True))
        if rng.random() < 0.75:
            used = set(RESERVED)
            for old in FAMILIAR:
                while True:
                    label = rng.choice(string.ascii_uppercase)
                    label += "".join(rng.choices(string.ascii_lowercase, k=rng.randrange(0, 8)))
                    if label not in used:
                        names[old] = label
                        used.add(label)
                        break
        prefix = row.prompt[-1]["content"].split("\n", 1)[0]
        if rng.random() < 0.75:
            prefix += rng.choice((" Sample ", " Series ", " Set ", " Run ")) + str(rng.randrange(100))
        result.append(transform(row, names, prefix))
    return result


def transfer(rows: list[Pair], variant: str) -> list[Pair]:
    """Apply fixed, disjoint transfer checks without modifying the correct responses."""
    vocabularies = {"short": SHORT, "new_words": TRANSFER, "shared_endings": SHARED_ENDINGS,
                    "longer_request": FAMILIAR}
    mapping = dict(zip(FAMILIAR, vocabularies[variant], strict=True))
    result = []
    for row in rows:
        if row.split != "test":
            raise ValueError("Transfer variants require test examples.")
        prefix = row.prompt[-1]["content"].split("\n", 1)[0]
        if variant == "longer_request":
            prefix += " Check the record before answering."
        result.append(transform(row, mapping, prefix))
    return result
