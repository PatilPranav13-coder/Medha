"""Local rehearsal and genuinely held-out spellings for the Nivo continuation."""
from __future__ import annotations

import hashlib
import re

from medha_local_llm import instruction_data as old, nivo_numbers as prior, remember, train, transfer_data
from medha_local_llm.nivo_pilot import dialogue, serialize
from medha_local_llm.train import Conversation

# Keep all four names from the prior failure set out of the data, in every role.
RESERVED = ("Uma", "Kiran", "Kai", "Ava")
FRESH = ("Imani", "Nils", "Juno", "Yara", "Devon", "Luz", "Aiko", "Tariq")
PRACTICE = ("Emil", "Nora", "Sofia", "Vikram", "Sara", "Neel", "Lin", "Hari",
            "Ira", "Omar", "Priya", "Noah", "Lila", "Theo", "Kim", "Max",
            "Rosa", "Zara", "Ren", "Mina", "Yuki", "Remy", "Anil", "Rhea")
# Alternative name questions authored separately from remember.py's test suffixes.
QUESTIONS = {
    "English": (("Tell me the first name I mentioned.", "Give my original name again."),
                ("Which name do I use now?", "Give my current name again.")),
    "Hindi": (("सबसे पहला नाम कौन सा था?", "पहला नाम दोहराओ।"),
              ("अभी मेरा नाम क्या है?", "वर्तमान नाम दोहराओ।")),
    "Marathi": (("सुरुवातीचे नाव काय?", "पहिले नाव पुन्हा सांग."),
                ("सध्याचे नाव काय?", "आताचे नाव पुन्हा सांग.")),
    "Tamil": (("முதல் பெயர் என்ன?", "பழைய பெயரைச் சொல்லவும்."),
              ("இப்போது என் பெயர் என்ன?", "தற்போதைய பெயரைச் சொல்லவும்.")),
    "Malayalam": (("ആദ്യം പറഞ്ഞ പേര്?", "ആദ്യ പേര് ആവർത്തിക്കൂ."),
                  ("ഇപ്പോൾ എന്റെ പേര് എന്താണ്?", "ഇപ്പോഴത്തെ പേര് ആവർത്തിക്കൂ.")),
    "Arabic": (("ما الاسم الأول الذي ذكرته؟", "كرر اسمي السابق."),
               ("ما الاسم المعتمد الآن؟", "كرر اسمي الحالي.")),
    "Japanese": (("最初に伝えた名前は？", "前の名前をもう一度。"),
                 ("現在の名前は？", "今の名前をもう一度。")),
    "Chinese": (("一开始的名字是什么？", "重复原来的名字。"),
                ("目前的名字是什么？", "重复现在的名字。")),
}


def extra_chats() -> list[Conversation]:
    rows = []
    for lang, spec in remember.LANGUAGES.items():
        for i, a in enumerate(PRACTICE):
            for variant in range(2):
                b = PRACTICE[(i + 3 + 8 * variant) % len(PRACTICE)]
                start = spec.introductions[variant].format(a)
                change = spec.changes[(i + variant) % 3].format(b)
                for questions, target in zip(QUESTIONS[lang], (a, b), strict=True):
                    rows.append(dialogue(start, spec.replies[0], change, spec.replies[1], questions[i % 2], target))
    # Distinguish polite introductions from the unrelated English starter tasks.
    for i, a in enumerate(PRACTICE + remember.NAMES):
        b = PRACTICE[(i + 5) % len(PRACTICE)]
        for intro in ("Please address me as {}.", "Please call me {} from now on.",
                      "You can call me {}.", "Hi, please call me {}.", "I'd prefer to be called {}."):
            for q, target in (("What name did I first use?", a), ("Give my current name.", b)):
                rows.append(dialogue(intro.format(a), "Okay.", f"Please use {b} instead.", "Updated.", q, target))
    return rows


def under_over(values: tuple[int, ...], *, test: bool = False) -> list[Conversation]:
    rows = []
    for n in values:
        for term, sign in (("under", "<"), ("over", ">")):
            for action, expr in (("sum", "x"), ("count", "1")):
                answer = f"def solve(xs):\n    return sum({expr} for x in xs if x {sign} {n})\n"
                templates = (
                    f"Write Python solve(xs). Consider only elements strictly {term} {n}. Give their {action}.",
                    f"Python: {action} the entries {term} {n}. Use solve(xs).",
                    f"Define solve(xs) to take the {action} of items strictly {term} {n} in Python.",
                    f"Python function solve(xs) required. Filter values {term} {n} and return their {action}.",
                    f"The limit is {n}. For values strictly {term} this limit, compute their {action}. Write solve(xs).",
                    f"Using {n} as a threshold, {action} entries {term} it. Code solve(xs) in Python.",
                    f"Only use values strictly {term} {n} in solve(xs). Python please. Return the {action}.",
                ) if not test else (
                    f"Implement solve(xs) in Python. Ignore everything except numbers {term} {n}. Find their {action}.",
                    f"I need the {action} of values strictly {term} {n} in a function solve(xs). Give only Python.",
                )
                rows.extend(dialogue(q, answer) for q in templates)
    return rows


def fresh_names() -> dict[str, list[Conversation]]:
    result = {}
    for lang, spec in remember.LANGUAGES.items():
        rows = result[lang] = []
        for i, a in enumerate(FRESH):
            b = FRESH[(i + 3) % len(FRESH)]
            for question, target in ((spec.initial[2], a), (spec.current[2], b)):
                rows.append(dialogue(spec.introductions[3].format(a), spec.replies[0],
                                     spec.changes[2].format(b), spec.replies[1], question, target))
    return result


def validate(rows: list[Conversation], valid: list[Conversation]) -> None:
    transfer_data.validate(rows, valid)
    withheld = re.compile(r"(?<![A-Za-z])(?:" + "|".join(RESERVED + FRESH) + r")(?![A-Za-z])", re.I)
    if any(withheld.search(msg["content"]) for row in rows + valid for msg in row):
        raise ValueError("Held-out spelling entered the continuation.")
    held = under_over(prior.UNSEEN, test=True) + old.flatten(fresh_names())
    train.check_splits(rows + valid, held)
    patterns = {re.sub(r"\d+", "#", row[0]["content"]) for row in held if len(row) == 2}
    if any(re.sub(r"\d+", "#", row[0]["content"]) in patterns for row in rows + valid):
        raise ValueError("The additional list prompt wording must remain held out.")


def datasets() -> tuple[list[Conversation], list[Conversation]]:
    rows, valid = transfer_data.dialogue_datasets()
    single = [r for r in rows if len(r) == 2 and hashlib.sha256(serialize([r])).digest()[0] < 140]
    multi = [r for r in rows if len(r) > 2 and hashlib.sha256(serialize([r])).digest()[1] < 98]
    values = tuple(x for x in prior.VALUES if x not in prior.ORIGINAL)
    # Revisit both number and comparison orders to limit forgetting.
    rehearsed = old.focused([], values)
    practice = [r for r in rehearsed if len(r) == 2 or r[-2]["content"] in ("And after that?", "What do I do next?")]
    data = single + multi + practice + under_over(values)
    formulas = transfer_data.substitutions(values)
    data += [r for i, r in enumerate(formulas) if i // 8 % 2 == 0]
    data += transfer_data.complete_turns(extra_chats())
    data = train.distinct_chats(data)
    validate(data, valid)
    return data, valid
