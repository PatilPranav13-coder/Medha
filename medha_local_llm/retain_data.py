"""Authored training and held-out tasks for the six-block continuation."""

from __future__ import annotations

import random

from medha_local_llm import instruction_data as instructions
from medha_local_llm import nivo_numbers, remember, train, train_core
from medha_local_llm.nivo_pilot import dialogue

Groups = dict[str, list[train.Conversation]]


def extended(split: str) -> Groups:
    """Balance polarity and direction contrasts. Separate people and predicates by split."""
    i = ("train", "validation", "test").index(split)
    people = (
        "Arlo Devin Safia Sara Dora Kimmy Lani Evan Lois Doug Nate Sofie Juno Edwin Luis Percy",
        "Enzo Aki Elise Thom",
        "Freda Mahir Esme Toshi",
    )[i].split()
    conditions = ("safe calm busy awake late tired ready cold", "absent sore", "silent ill")[i].split()
    nouns = (
        "lanets virels daffos zulps korins telvos wemms brels swips jals pomps quons",
        "volps jibs gonts droms",
        "duffs drabs florps numbs",
    )[i].split()
    groups = {k: [] for k in ("status", "order", "inclusion", "implication", "abilities")}
    for j, a in enumerate(people):
        b, c, d = [people[(j + n) % len(people)] for n in (1, 2, 3)]
        for prop in conditions:
            for subject, verb, y in ((a, "was", "Yes"), (a, "was not", "No"), (b, "was", "Unknown")):
                groups["status"].append(dialogue(f"{subject} {verb} {prop}. Was {a} {prop}?", y))
        for forward, back in (
            ("ran faster than", "outrun"),
            ("finished ahead of", "finish ahead of"),
            ("ran slower than", "run slower than"),
            ("finished behind", "finish behind"),
        ):
            lead = f"{b} {forward} {c}. {a} {forward} {b}."
            for x, z, y in ((a, c, "Yes"), (c, a, "No"), (a, d, "Unknown")):
                groups["order"].append(dialogue(f"{lead} Did {x} {back} {z}?", y))
        for item, active in (("lamp", "lit"), ("door", "open"), ("screen", "blank")):
            cond = conditions[j % len(conditions)]
            premise = f"If {a} is {cond}, the {item} is {active}."
            for fact, q, label in (
                (f"{a} is {cond}", f"the {item} {active}", "Yes"),
                (f"The {item} is not {active}", f"{a} {cond}", "No"),
                (f"The {item} is {active}", f"{a} {cond}", "Unknown"),
            ):
                groups["implication"].append(dialogue(f"{premise} {fact}. Is {q}?", label))
        for job, ability in (("climber", "paint"), ("driver", "fence"), ("baker", "run")):
            for determiner, person, y in (("All", a, "Yes"), ("No", a, "No"), ("No", b, "Unknown")):
                groups["abilities"].append(
                    dialogue(f"{determiner} {job}s can {ability}. {person} is a {job}. Can {a} {ability}?", y)
                )
    for j, a in enumerate(nouns):
        for stride in (1, 2, 3) if i == 0 else (1,):
            b, c, d = [nouns[(j + n * stride) % len(nouns)] for n in (1, 2, 3)]
            prefix = f"{a.title()} are {b}. {b.title()} are {c}."
            for x, z, y in ((a, c, "Yes"), (c, a, "Unknown"), (a, d, "Unknown")):
                groups["inclusion"].append(dialogue(f"{prefix} Does it follow that {x} are {z}?", y))
    rules = (
        (
            "skate skated pass",
            "fly flew ticket",
            "drive drove permit",
            "swim swam badge",
            "qualify qualified certificate",
            "vote voted card",
        ),
        ("sail sailed licence", "park parked voucher"),
        ("register registered form", "attend attended invitation"),
    )[i]
    groups.update(requirements=[], events=[], calendar=[], products=[])
    for a in people:
        for rule in rules:
            verb, past, item = rule.split()
            article = "an" if item[0] in "aeiou" else "a"
            need = f"{article} {item}"
            prefix = f"To {verb} you must have {need}."
            for fact, question, label in (
                (f"{a} {past}", f"have {need}", "Yes"),
                (f"{a} had {need}", verb, "Unknown"),
                (f"{a} did not have {need}", verb, "No"),
            ):
                groups["requirements"].append(dialogue(f"{prefix} {fact}. Did {a} {question}?", label))
            prefix = f"If {a} {past}, the bell rang."
            for fact, question, label in (
                (f"{a} {past}", "the bell ring", "Yes"),
                ("The bell rang", f"{a} {verb}", "Unknown"),
                ("The bell did not ring", f"{a} {verb}", "No"),
            ):
                groups["events"].append(dialogue(f"{prefix} {fact}. Did {question}?", label))
    days = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
    for j, day in enumerate(days):
        for n in ((2, 3, 4, 5, 7, 9, 12, 14), (6, 10), (8, 11))[i]:
            for word, sign in (("after", 1), ("before", -1)):
                groups["calendar"].append(dialogue(f"Which day comes {n} days {word} {day}?", days[(j + n * sign) % 7]))
    for n in ((2, 3, 4, 5, 6, 7), (8, 10), (9, 11))[i]:
        for m in range(2, 10):
            for unit in ("boxes", "bags", "crates"):
                groups["products"].append(
                    dialogue(f"There are {n} {unit} with {m} apples each. How many apples altogether?", str(n * m))
                )
    return groups


def replay() -> Groups:
    """Sample training splits only. Guarantee coverage even of small language groups."""
    rng = random.Random(912)
    pool = {}
    values = tuple(i for i in nivo_numbers.VALUES if i not in nivo_numbers.ORIGINAL)
    for family, groups, limit in (
        ("memory", remember.conversations("train"), 22),
        ("tutoring", remember.tutoring("train"), 10),
        ("instructions", instructions.multilingual(values, "train"), 20),
        ("code", instructions.coding(values, "train"), 24),
    ):
        for lang, batch in groups.items():
            pop = train.distinct_chats(batch)
            pool[family + "_" + lang] = rng.sample(pop, min(len(pop), limit))
    for family, batch, limit in (
        ("preferences", instructions.preferences("train"), 80),
        ("corrections", instructions.corrections(values, "train"), 80),
        ("topics", instructions.topics("train"), 64),
    ):
        pop = train.distinct_chats(batch)
        pool[family] = rng.sample(pop, min(len(pop), limit))
    return pool


def flatten(groups: Groups) -> list[train.Conversation]:
    return train.distinct_chats([r for g in groups.values() for r in g])


def scope_data() -> list[train.Conversation]:
    return train.distinct_chats(instructions.chat_variants() + nivo_numbers.training_rows(consolidate=True)[::13])


def practice():
    groups = {**train_core.examples("train"), **extended("train")}
    legacy = replay()
    current, old = flatten(groups), flatten(legacy)
    validation = flatten({**train_core.examples("validation"), **extended("validation")})
    test = flatten({**train_core.examples("test"), **extended("test")})
    train.check_splits(current + old + scope_data(), validation)
    train.check_splits(current + old + validation + scope_data(), test)
    return groups, legacy, validation


def scope_prompts() -> list[str]:
    """Vary syntax and add unrelated facts for scope training only."""
    variants = []
    for row in train_core.examples("train")["evidence"]:
        fact, question = row[0]["content"].split(". Is ")
        person, status = question[:-1].split()
        for lead in ("Is it known that", "Might we conclude that", "Does this mean", "Can we assume that"):
            variants.append(f"{fact}. {lead} {person} is {status}?")
        for aside in ("Dana is helpful", "Greg was a runner", "It is Saturday", "Cora is not a driver"):
            variants.append(f"{aside}. {fact}. Is {question}")
            variants.append(f"{fact}. {aside}. Is {question}")
    return variants
