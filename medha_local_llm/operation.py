"""Recognize two-operand English requests without using the numbers as class hints."""

from __future__ import annotations

import re
import zlib

try:
    from .english import number
    from .recovery_pointer import BUCKETS
except ImportError:
    from english import number
    from recovery_pointer import BUCKETS

INVALID = set(
    """hundred thousand million billion half halves quarter quarters pair pairs double triple twice thrice
    more less extra left minus plus remaining add sum difference reduced remove lost gave sold discount not don't
    ratio remainder decimal percent compare explain write code python javascript formula function translate
    instead before after week daily""".split()
)


def read(text: str) -> tuple[list[int], int, int] | None:
    """Accept positive integers, simple number words and hyphenated tens."""
    if len(text) > 240 or not text.isascii() or not re.fullmatch(r"""[A-Za-z0-9' ,?.-]+""", text):
        return None
    if re.search(r"\d[.,-]\d|-\d|\d[a-z]|[a-z]\d", text, re.I):
        return None
    words = re.findall(r"[a-z]+(?:-[a-z]+)?|\d+", text.lower())
    if not words or len(words) > 36 or INVALID.intersection(words):
        return None
    values = []
    tokens = []
    for i, w in enumerate(words):
        count = number(w)
        if w == "dozen":
            if i and words[i - 1] == "a":
                tokens.pop()
            elif i and tokens[-1] == "@":
                return None
            count = 12
        if count is None:
            tokens.append(w)
        else:
            if not 1 <= count <= 999999 or tokens[-1:] == ["@"]:
                return None
            values.append(count)
            tokens.append("@")
    if len(values) != 2:
        return None
    # Position relative to the operands separates "split N into M" from
    # "how many M fit in N". Masked forms share weights across magnitudes.
    a = tokens.index("@")
    b = tokens.index("@", a + 1)
    keys = [*tokens]
    keys.extend(x + " " + y for x, y in zip(["^"] + tokens, tokens + ["$"]))
    for label, part in (("start", tokens[:a]), ("between", tokens[a + 1 : b]), ("end", tokens[b + 1 :])):
        keys.extend(label + "/" + word for word in part)
    features = [1 + zlib.crc32(("arithmetic/" + k).encode()) % BUCKETS for k in keys]
    return features, values[0], values[1]


def arithmetic_request(text: str) -> bool:
    """Limit the learned reader to explicit, single-operation questions."""
    words = re.findall("[a-z]+", text.lower())
    if not words or text.count("?") > 1:
        return False
    # A number being sought is another operand, even if only two
    # literal values were found. Never treat an unknown as a factor.
    if {"number", "unknown", "variable", "x"}.intersection(words):
        return False
    if not re.search(
        r"\b(?:how (?:many|much|often)|what(?:'s| is| do| does| are)|find|calculate|compute|count)\b"
        r"|^(?:please )?(?:give|multiply|divide|split|share|distribute)\b",
        text,
        re.I,
    ):
        return False
    cues = {
        "times",
        "multiply",
        "multiplied",
        "product",
        "each",
        "apiece",
        "per",
        "cost",
        "costs",
        "divide",
        "divided",
        "quotient",
        "split",
        "share",
        "shared",
        "distributed",
        "equally",
        "evenly",
        "fit",
        "groups",
        "packs",
        "sets",
    }
    return bool(cues.intersection(words))
