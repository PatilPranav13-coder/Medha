"""Original instruction examples. Development and test identities never enter training."""
from __future__ import annotations

from dataclasses import dataclass
import random

SYSTEM = "You are Medha, a helpful assistant. Follow the request carefully. Use the provided evidence and ask when essential information is missing."


@dataclass(frozen=True)
class Example:
    skill: str
    # Alternate user/assistant turns ending with the new user request.
    history: tuple[str, ...]
    answer: str
    key: str

    def messages(self) -> list[dict[str, str]]:
        return [{"role": "system", "content": SYSTEM}] + [
            {"role": "user" if i % 2 == 0 else "assistant", "content": content}
            for i, content in enumerate(self.history)
        ]


_NAMES = ("Alder Aspen Birch Clover Cypress Dahlia Elder Fern Hazel Iris Jasmine Laurel Maple Moss Olive Orchid "
          "Palm Pine Reed Rose Sage Spruce Willow Yew Acacia Basil Cactus Elm Lotus Oak Poppy Tulip "
          "Lily Rue Linden Bamboo Juniper Cedar Fennel Anise Pepper Saffron Thyme Nettle Violet Zinnia "
          "Primrose Heather Jasminewood Magnolia Marigold Teak Cherry Camellia Peony Dogwood Redbud Beech "
          "Ash Walnut Mimosa Daisy Coriander Tamarind "
          "Cocoa Aster Plum Rowan Ginger Amaranth Parsley Agave Fig Yarrow Ivy Sorrel Rosehip Oat Lemon Briar").split()


def examples(split: str, curriculum: int = 1) -> list[Example]:
    """Four domains, grouped by identity before generating any instruction."""
    groups = {"train": range(40), "dev": range(40, 48), "test": range(48, 64)}
    if curriculum == 2:
        groups["test"] = range(64, 80)
    elif curriculum != 1:
        raise ValueError("Unknown instruction curriculum.")
    items = []
    for i in groups[split]:
        rng = random.Random(4981 + i)
        name = _NAMES[i]
        tag = f"{name}-{310+i}"
        other = f"Rack-{620+i}"
        new = f"{name}-{910+i}"
        key = tag
        changed = i % 2 == 0
        if split == "test":
            request = "Which tag should we put on the sample? Give only the tag."
            correction = f"Please relabel the sample as {new} instead." if changed else f"The spare rack is {other}."
        else:
            request = rng.choice(("What is the current sample tag? Reply only with the tag.",
                                  "Give me just the final sample tag.", "Return only the sample tag we settled on."))
            correction = f"Correction, use {new} for the sample." if changed else f"Use {other} for the spare rack."
        items.append(Example("conversation", (
            f"Let's log a sample with tag {tag}.", f"I've noted {tag} for this conversation.",
            correction, "Understood.",
            "What should I include in a test log?", "Include the date, setup, observations and any anomalies.",
            request), new if changed else tag, key))

        # A mixture of present and absent evidence, with randomized sign, unit and record order.
        unit = rng.choice(("mV", "°C", "Pa", "kPa"))
        a = f"{rng.choice(('-', ''))}{i+14}.{rng.randrange(1, 10)} {unit}"
        b = f"{i+104}.{rng.randrange(1, 10)} {unit}"
        order = i % 3
        records = [f"{tag} measured {a}.", f"{other} measured {b}."]
        if order == 1:
            records.reverse()
        who = new if order == 2 else tag
        sources = f"[1] {records[0]}\n[2] {records[1]}"
        question = (f"Look up {who}. Give only the reading, unit and [source number], or unknown if absent."
                    if split == "test" else
                    f"Find the measurement for {who}. Return only value unit [source number] or unknown if missing.")
        if curriculum == 2 and split == "test":
            question = (f"Report the reading for {who}. Include its unit and [source number] only. "
                        "Answer unknown for a missing record.")
        items.append(Example("evidence", (sources + "\n" + question,),
                             "unknown" if order == 2 else f"{a} [{order+1}]", key))

        if curriculum == 2 and split != "test":
            items.extend(_extra_readings(i, key, name))

        # Code strings are compared as text. Model output is never executed.
        function = "scale_" + name.lower()
        multiplier = 2 + i
        language = "Python" if i % 2 else "JavaScript"
        code = (f"def {function}(x):\n    return x * {multiplier}" if language == "Python" else
                f"function {function}(x) {{ return x * {multiplier}; }}")
        prompt = (f"In {language}, implement {function}(x) to multiply x by {multiplier}."
                  if split != "test" else
                  f"Write a {language} function named {function} with argument x. Return {multiplier} times x.")
        items.append(Example("code", (prompt + " Give only the function, without markdown.",), code, key))

        # Keep arbitrary identifiers out of model-specific control tokens.
        location = f"Bay {i+3}"
        topic = f"{name} inspection"
        prompt = (f"Make a one-line calendar label from location {location} and event {topic}."
                  if split == "test" else f"Format an event label. Event is {topic}. Location is {location}.")
        items.append(Example("format", (prompt + " Use event (location) with no other text.",
                              ), f"{topic} ({location})", key))
    return items


def _extra_readings(i: int, key: str, name: str) -> list[Example]:
    """Vary the records independently from their order, units and request format."""
    rng = random.Random(74091 + i)
    prompts = (
        "Give the reading of {}. Reply with value unit [source number] or unknown.",
        "Extract {}. Write only the measurement with its unit and [record number], or unknown if not listed.",
        "What did {} measure? Only return value unit [source number]. If missing, return unknown.",
        "For {} return the reading and unit followed by [source number]. Say unknown if missing.",
        "Find {} in the data. Output just value unit [source number] or unknown for no match.",
        "Read the result for {}. Give just the number, unit and [source number] or unknown if absent.",
    )
    items = []
    for variant in range(3):
        tag = f"{name}-{420+3*i+variant}"
        distractor = f"Rack-{760+3*i+variant}"
        missing = f"{name}-{150+3*i+variant}"
        unit = rng.choice(("mV", "°C", "Pa", "kPa"))
        readings = [f"{rng.choice(('-', ''))}{rng.randint(10, 99)}.{rng.randrange(10)} {unit}" for _ in range(2)]
        position = (variant+i) % 3
        rows = [f"{tag} measured {readings[0]}.", f"{distractor} measured {readings[1]}."]
        if position == 1 or (position == 2 and i % 2):
            rows.reverse()
        query = rng.choice(prompts).format(missing if position == 2 else tag)
        text = f"[1] {rows[0]}\n[2] {rows[1]}\n{query}"
        answer = "unknown" if position == 2 else f"{readings[0]} [{position+1}]"
        items.append(Example("evidence", (text,), answer, key))
    return items
