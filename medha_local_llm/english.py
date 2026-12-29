"""Normalize small English word problems into evidence graphs or integer operations."""

from __future__ import annotations

import re

try:
    from .deduction import MAX_CLAUSES, RESERVED, Problem
    from .recovery_pointer import Classifier, features
except ImportError:
    from deduction import MAX_CLAUSES, RESERVED, Problem
    from recovery_pointer import Classifier, features

# Mask names when fitting the direction of an ordering statement. At inference
# the model sees the predicate. The parser restricts it to known comparatives.
FORMS = (
    (
        "ran faster than",
        "run faster than",
        "outrun",
        "outran",
        "was faster than",
        "beat",
        "finish ahead of",
        "finished ahead of",
    ),
    (
        "ran slower than",
        "run slower than",
        "trailed",
        "trail",
        "was slower than",
        "lost to",
        "lose to",
        "finish behind",
        "finished behind",
    ),
)
RACE = re.compile(r"([a-z]+) (" + "|".join(re.escape(x) for group in FORMS for x in group) + r") ([a-z]+)")
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
SMALL = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
NUMBERS = {n: i for i, n in enumerate(SMALL)}
NUMBERS.update({n: i * 10 for i, n in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)})
NUM = r"([0-9]{1,4}|[a-z]+(?:-[a-z]+)?)"
GROUPS = re.compile(
    rf"(?:there are )?{NUM} ([a-z]+) (?:contain|have|hold|with|carry) {NUM} ([a-z]+) each[.] how many ([a-z]+)(?: are there| in total| are there in total)?[?](?: answer with a number[.])?"
)
DATE = re.compile(
    rf"today is ([a-z]+)[.] what day (?:will it be in {NUM} days?|was it {NUM} days? ago)[?](?: one word[.])?"
)


def number(text: str) -> int | None:
    if text.isdecimal():
        return int(text)
    if "-" in text:
        tens, units = text.split("-")
        if NUMBERS.get(tens, 0) >= 20 and 1 <= NUMBERS.get(units, 0) < 10:
            return NUMBERS[tens] + NUMBERS[units]
    return NUMBERS.get(text)


def calculate(text: str) -> str | None:
    if m := GROUPS.fullmatch(text):
        x, containers, y, objects, query = m.groups()
        a, b = number(x), number(y)
        if a is None or b is None or objects != query or containers == objects:
            return None
        return str(a * b)
    if m := DATE.fullmatch(text):
        day, forward, back = m.groups()
        distance = number(forward or back)
        if distance is None or day.title() not in DAYS:
            return None
        return DAYS[(DAYS.index(day.title()) + (distance if forward else -distance)) % 7]
    return None


def races(model: Classifier, facts: list[str], question: str) -> Problem | None:
    if not question.startswith("did "):
        return None
    relations = []
    for clause in [*facts, question[4:]]:
        match = RACE.fullmatch(clause)
        if not match or {match[1], match[3]} & RESERVED:
            return None
        relations.append(match.groups())
    directions = model.predict([features("race", rel) for _, rel, _ in relations])
    if any(label == 0 for _, label in directions):
        return None
    links = [(x, y) if label == 1 else (y, x) for (x, _, y), (_, label) in zip(relations, directions, strict=True)]
    return Problem(links[:-1], [], links[-1], True, min(p for p, _ in directions))


def past_forms(verb: str) -> set[str]:
    past = verb + "d" if verb.endswith("e") else verb + "ed"
    if verb.endswith("y") and verb[-2:-1] not in "aeiou":
        past = verb[:-1] + "ied"
    return {past, {"run": "ran", "go": "went", "win": "won", "leave": "left", "fly": "flew"}.get(verb, past)}


def requirement(facts: list[str], question: str) -> Problem | None:
    if len(facts) != 2:
        return None
    rule = re.fullmatch(r"you can only ([a-z]+) with (?:a|an) ([a-z]+)", facts[0])
    ask = re.fullmatch(r"did ([a-z]+) (.+)", question)
    if not rule or not ask or ask[1] in RESERVED:
        return None
    verb, item = rule.groups()
    owner = "@" + ask[1]
    if not facts[1].startswith(ask[1] + " "):
        return None
    evidence = facts[1].split(" ", 1)[1]
    a, b = "action " + verb, "has " + item
    possessions = {f"have {article} {item}" for article in ("a", "an")}
    if ask[2] in possessions:
        target = b
    elif ask[2] == verb:
        target = a
    else:
        return None
    links, excludes = [(a, b)], []
    if evidence in past_forms(verb):
        links.append((owner, a))
    elif evidence in {p.replace("have ", "had ") for p in possessions}:
        links.append((owner, b))
    elif evidence.startswith("did not ") and evidence[8:] in possessions:
        excludes.append((owner, b))
    else:
        return None
    return Problem(links, excludes, (owner, target))


def events(facts: list[str], question: str) -> Problem | None:
    if len(facts) != 2:
        return None
    rule = re.fullmatch(r"if it ([a-z]+)s, (?:then )?(the [a-z]+) (?:gets|becomes) ([a-z]+)", facts[0])
    if not rule:
        return None
    verb, subject, state = rule.groups()
    if state in RESERVED or verb in RESERVED:
        return None
    event = "event " + verb
    effect = subject + " " + state
    world = "@facts"
    links, excludes = [(event, effect)], []
    fact = facts[1]
    if fact in {"it " + p for p in past_forms(verb)}:
        links.append((world, event))
    elif fact in {subject + " " + p + " " + state for p in ("got", "is", "was", "became")}:
        links.append((world, effect))
    elif fact in {subject + " " + p + " " + state for p in ("did not get", "is not", "was not")}:
        excludes.append((world, effect))
    else:
        return None
    if question == f"did it {verb}":
        target = event
    elif question in {f"did {subject} get {state}", f"is {subject} {state}", f"was {subject} {state}"}:
        target = effect
    else:
        return None
    return Problem(links, excludes, (world, target))


def classes(facts: list[str], question: str) -> Problem | None:
    # Bare plurals are read universally in these formal deduction tasks.
    query = re.fullmatch(r"does it follow that ([a-z]+s) are ([a-z]+s)", question)
    if not query:
        return None
    links, excludes = [], []
    for fact in facts:
        match = re.fullmatch(r"(?:(all|no) )?([a-z]+s) are ([a-z]+s)", fact)
        if not match or {match[2], match[3]} & RESERVED:
            return None
        (excludes if match[1] == "no" else links).append((match[2], match[3]))
    return Problem(links, excludes, query.groups())


def capabilities(facts: list[str], question: str) -> Problem | None:
    ask = re.fullmatch(r"can ([a-z]+) ([a-z]+)", question)
    if not ask or RESERVED.intersection(ask.groups()):
        return None
    links, excludes = [], []
    for fact in facts:
        if m := re.fullmatch(r"(all|no) ([a-z]+s) can ([a-z]+)", fact):
            (links if m[1] == "all" else excludes).append((m[2], "can " + m[3]))
        elif m := re.fullmatch(r"([a-z]+) is an? ([a-z]+)(?: and (?:thus )?an? ([a-z]+))?", fact):
            if m[1] in RESERVED:
                return None
            for noun in (m[2], m[3]):
                if noun:
                    plural = noun + "es" if noun.endswith(("ch", "sh", "s", "x")) else noun + "s"
                    links.append(("@" + m[1], plural))
        elif m := re.fullmatch(r"all ([a-z]+s) ([a-z]+)", fact):
            if m[2] in RESERVED:
                return None
            # A habitual action supplies no ability or occupation by itself.
            links.append((m[1], "does " + m[2]))
        else:
            return None
    return Problem(links, excludes, ("@" + ask[1], "can " + ask[2]))


def parse(text: str, classifier: Classifier) -> Problem | str | None:
    if not 8 <= len(text) <= 600 or not text.isascii() or text.count("?") != 1:
        return None
    text = " ".join(text.lower().split())
    if result := calculate(text):
        return result
    if not text.endswith("?"):
        return None
    *facts, question = re.split(r"[.;] ", text[:-1])
    if not 1 <= len(facts) <= MAX_CLAUSES:
        return None
    return (
        classes(facts, question)
        or capabilities(facts, question)
        or events(facts, question)
        or requirement(facts, question)
        or races(classifier, facts, question)
    )
