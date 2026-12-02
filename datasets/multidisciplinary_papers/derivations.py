"""Keep bounded author-written equation transitions within their original section."""
from __future__ import annotations

import hashlib
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator

from .equations import CLOSE as MATH_CLOSE, OPEN as MATH_OPEN, SPANS, Unsupported, inline, relation_count
from .prepare import EXCLUDED

OPEN = "⟦DERIVATION "
CLOSE = " DERIVATION⟧"
MAX_PASSAGE = 2700
NOTE = ("English author prose and supported publisher MathML rendered as inert Unicode/LaTeX-style text. "
        "Delimiters mark selected adjacent relations linked by an author's stated mathematical operation. "
        "Figures, tables, quoted blocks and unsupported formula paragraphs omitted. "
        "Source: U.S. National Library of Medicine, PMC Open Data, frozen article version; later revisions may exist.")
OPERATIONS = re.compile(
    r"\b(?:substitut(?:ing|ed|ion\s+(?:of|into))|insert(?:ing|ed)\s+(?:the|this|eq|equation)|"
    r"rearrang(?:ing|ement|ed)|differentiat(?:ing|ion\s+(?:of|with))|integrating\s+(?:both|over|from|the|eq)|"
    r"(?:combining|eliminating|linearizing|linearising|expanding|simplifying)\s+(?:the|both|these|this|eq|equation)|"
    r"(?:taking|take)\s+(?:the\s+)?(?:logarithm|log|derivative|square root|limit)|"
    r"(?:dividing|multiplying|subtracting|squaring|integrating)\s+both\s+sides|"
    r"(?:solving|inverting)\s+(?:this|the equation|eq\.?|equation)|"
    r"(?:first|second)[- ]order\s+(?:Taylor\s+)?expansion|Taylor\s+(?:series|expansion))\b", re.I)
PASSAGES = re.compile(re.escape(OPEN) + r"(.*?)" + re.escape(CLOSE), re.DOTALL)


def steps(text: str) -> Iterator[tuple[int,int]]:
    """Match distinct relations joined by an explicit operation in prose outside the math."""
    previous = None
    for match in SPANS.finditer(text):
        if not relation_count(match.group()):
            continue
        if previous is not None and match.end() - previous.start() <= MAX_PASSAGE:
            bridge = SPANS.sub(" ",text[previous.end():match.start()])
            if (previous[1] != match[1] and 3 <= len(bridge.split()) <= 120 and OPERATIONS.search(bridge)):
                yield previous.start(), match.end()
                previous = None  # Adjacent accepted passages must never double-count a shared equation.
                continue
        previous = match


def annotate(blocks: list[str]) -> Iterator[str]:
    text = "\n\n".join(blocks)
    pieces: list[str] = []
    end = 0
    for start, stop in steps(text):
        # Remove paragraph breaks only inside a selected passage, so it can be stored atomically.
        pieces.extend((text[end:start],OPEN," ".join(text[start:stop].split()),CLOSE))
        end = stop
    pieces.append(text[end:])
    yield from (part for part in "".join(pieces).split("\n\n") if part)


def blocks(node: ET.Element) -> Iterator[str]:
    group: list[str] = []
    for child in node:
        tag = child.tag.split("}")[-1]
        if tag in {"p","disp-formula"}:
            try:
                value = " ".join(inline(child).split())
            except Unsupported:
                value = ""
            if value and "@" not in value:
                group.append(value)
                continue
        # An excluded illustration, unsupported equation or section boundary breaks the chain.
        yield from annotate(group)
        group.clear()
        if tag not in EXCLUDED and tag not in {"p","disp-formula","title","label","caption"}:
            yield from blocks(child)
    yield from annotate(group)


def passage_bytes(texts: Iterable[str]) -> Iterator[bytes]:
    """Validate each marked transition and yield its canonical, ordered UTF-8 contents."""
    for text in texts:
        matches = PASSAGES.findall(text)
        if (len(matches) != text.count(OPEN) or len(matches) != text.count(CLOSE)
                or any(OPEN in item for item in matches)):
            raise ValueError("A marked derivation is malformed or crosses a document boundary")
        for item in matches:
            if list(steps(item)) != [(0,len(item))] or not item.startswith(MATH_OPEN) or not item.endswith(MATH_CLOSE):
                raise ValueError("Marked passage is missing its source relation, transformation or resulting relation")
            yield unicodedata.normalize("NFC",item).encode()


def inventory(texts: Iterable[str]) -> tuple[int,str]:
    digest = hashlib.sha256()
    count = 0
    for raw in passage_bytes(texts):
        digest.update(len(raw).to_bytes(4,"big"))
        digest.update(raw)
        count += 1
    return count,digest.hexdigest()
