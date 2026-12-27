"""Bind a research claim to text in this turn, independently of the model's opinion.

Offsets are Unicode code points in the saved field, with an exclusive end.
These checks establish textual support, not the truth of a paper.
"""
from __future__ import annotations

import json
import re
from hashlib import sha256
from typing import Any

from websearch.ranking import SENTENCE_RE

Source = dict[str, Any]
_MARKER = re.compile(r"\[([1-9][0-9]{0,3})\]")
_ID = re.compile(r"\b([a-zA-Z][a-zA-Z0-9]{1,30})[-‐‑–](\d[\w-]{0,24})\b")
_MEASUREMENT = re.compile(
    r"(?i:measured|recorded|observed) (?P<quantity>[A-Za-z]+) (?:was|is) "
    r"(?P<reading>[+-]?\d+(?:\.\d+)? (?P<unit>[A-Za-zµμΩ%°]+))\.?"
)
# Only allow a short label for an explicit reading. Formulae, estimates and
# derived quantities need the original sentence, including its qualifications.
_UNITS = {
    "energy": {"J", "joule", "joules", "kJ", "Wh"},
    "power": {"W", "watt", "watts", "mW", "kW"},
    "mass": {"g", "kg", "mg", "grams"},
    "resistance": {"ohm", "ohms", "Ω"},
    "voltage": {"V", "volt", "volts", "mV"},
    "current": {"A", "ampere", "amperes", "mA"},
    "temperature": {"K", "°C", "°F"},
    "pressure": {"Pa", "kPa", "MPa"},
    "force": {"N", "newtons"},
}
_READING_CONTEXT = re.compile(
    r"\b(?:no|not|never|neither|without|uncertain|uncertainty|estimate\w*|up to|less than|more than|"
    r"approximately|about|at least|at most|only|expected|could|would|may|might|predict\w*|simulat\w*|"
    r"target|assum\w*|propos\w*|hypothetical|if|failed|incorrect|reject\w*|but|except|instead|"
    r"forecast\w*|projected|per|between|calculated|theoretical|claimed|denied|unconfirmed)\b|"
    r"n['’]t\b|[<>≥≤±~≈?%]|(?<!\w)[−–—]", re.I,
)


def identifiers(query: str) -> list[re.Pattern[str]]:
    """Match spelling variants of SR-24, without also accepting SR-240."""
    return [re.compile(r"(?<!\w)" + re.escape(prefix) + r"[-‐‑– ]?" + re.escape(suffix) + r"(?!\w)", re.I)
            for prefix, suffix in sorted(set(_ID.findall(query)))]


def _reading_sentence(query: str, claim: str, sentence: str) -> bool:
    match = _MEASUREMENT.fullmatch(claim)
    if not match or not query or _READING_CONTEXT.search(sentence):
        return False
    quantity = match["quantity"].casefold()
    if match["unit"] not in _UNITS.get(quantity, ()):
        return False
    words = set(re.findall(r"\w+", query.casefold()))
    if quantity not in words:
        return False
    subjects = words - {quantity, "a", "an", "the", "is", "was", "what", "which", "measured",
                        "recorded", "observed", "of", "for", "in", "how", "much"}
    # A mention elsewhere in the sentence is insufficient. Require the
    # requested subject immediately before an affirmative measurement verb.
    clause = re.fullmatch(
        r"(?:(?:the|a|an) )?([\w ]+?) (?:measured|recorded|delivered|stored|retained|produced|"
        r"drew|weighed|read|reached|was|is) " + re.escape(match["reading"]) +
        r"(?: (?:at|under|during|in|with) [\w ]+)?\.?", sentence, re.I,
    )
    if not clause or not subjects or set(clause[1].casefold().split()) != subjects:
        return False
    # Do not match a substring of a larger value, change a sign, drop the
    # denominator of a compound unit or pick one value from several.
    reading = re.search(r"(?<![\w.+−-])" + re.escape(match["reading"]) + r"(?=[.,;:]?(?:\s|$))", sentence)
    if reading is None or re.search(r"\d|[−+\-/]", sentence[:reading.start()] + sentence[reading.end():]):
        return False
    return True


def _support(query: str, claim: str, source: Source, catalogue: bool) -> tuple[str, int, int, str] | None:
    field = "title" if catalogue else "snippet"
    text = source.get(field, "")
    if not isinstance(text, str) or not text or not claim:
        return None
    if catalogue:
        if source.get("kind") in {"academic", "preprint"} and text == claim:
            return field, 0, len(text), "title"
        return None
    # Only full sentences or a sequence of them can count as a quotation.
    # A suffix such as "effective" must not match "the method was not effective".
    start = 0
    spans: list[tuple[int, int]] = []
    for stop in [*SENTENCE_RE.finditer(text), None]:
        end = stop.start() if stop else len(text)
        part = text[start:end]
        if part.strip():
            spans.append((start + len(part) - len(part.lstrip()), start + len(part.rstrip())))
        if stop:
            start = stop.end()
    ends = {end for _, end in spans}
    for begin, end in spans:
        claimed_end = begin + len(claim)
        if text.startswith(claim, begin):
            if claimed_end in ends:
                return field, begin, claimed_end, "excerpt"
            if claimed_end + 1 in ends and text[claimed_end] == ".":
                return field, begin, claimed_end + 1, "excerpt"
        if _reading_sentence(query, claim, text[begin:end]):
            return field, begin, end, "measurement"
    return None


def bind_spans(query: str, answer: str, sources: list[Source], *, catalogue: bool = False,
               generated: bool = False) -> list[Source]:
    """Return copies with locally calculated spans, or reject the whole draft."""
    if not sources:
        return []
    by_number = {s["n"]: {**s, "evidence_spans": []} for s in sources}
    if len(by_number) != len(sources):
        return []
    requested = identifiers(query)
    start = 0
    for index, marker in enumerate(_MARKER.finditer(answer)):
        if index >= 32:
            return []
        record = by_number.get(int(marker[1]))
        before = answer[start:marker.start()]
        if not record or not before or not before[-1].isspace():
            return []
        claim = before.strip()
        if generated:
            # Source material is plain text. Hidden markers in Markdown or
            # embedded external links cannot stand in for a visible citation.
            if any(c in claim for c in "[]\x60$<>\\") or "\n" in claim:
                return []
            if len(claim) >= 2 and (claim[0], claim[-1]) in {('"', '"'), ("“", "”")}:
                claim = claim[1:-1]
        support = _support(query, claim, record, catalogue)
        if not support:
            return []
        field, left, right, kind = support
        quote = record[field][left:right]
        if requested and not any(pattern.search(quote) for pattern in requested):
            return []
        record["evidence_spans"].append({
            "field": field, "start": left, "end": right, "kind": kind,
            "sha256": sha256(quote.encode("utf-8")).hexdigest(), "citation": marker.start(),
        })
        start = marker.end()
        if answer.startswith(".", start):
            start += 1
        if start < len(answer) and not answer[start].isspace():
            return []
    if answer[start:].strip() or not all(s["evidence_spans"] for s in by_number.values()):
        return []
    for record in by_number.values():
        record["evidence_digest"] = _binding_digest(answer, record)
    return list(by_number.values())


def _binding_digest(answer: str, record: Source) -> str:
    # A consistency check for stored receipts. It cannot authenticate a
    # publisher or defend against someone who can rewrite the entire record.
    fields = ("n", "title", "url", "snippet", "passage_sha256", "reader_path", "evidence_spans")
    data = [answer, *[record.get(field) for field in fields]]
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def intact_bindings(answer: str, records: list[Source]) -> bool:
    # Number-only records predate the span format. Freshly issued records
    # must agree for every citation, including repeated uses of one source.
    if not any("evidence_spans" in r or "evidence_digest" in r for r in records):
        return True
    return all(isinstance(r.get("evidence_spans"), list) and r["evidence_spans"]
               and r.get("evidence_digest") == _binding_digest(answer, r) for r in records)
