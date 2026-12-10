"""Source snapshots and answer validation shared by send, resend and regenerate."""
from __future__ import annotations

import asyncio
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from typing import Any
from urllib.parse import urlsplit

from websearch.answer import citations_are_valid
from websearch.ranking import Passage, rank_passages, sentence_candidates
from websearch.service import SearchService

Source = dict[str, Any]
ABSTENTION = "I don't know from the available sources. Try a more specific question or add a relevant project document."
_REFERENCE = re.compile(r"\[\s*[SD]?\s*\d+(?:[\s,;–-]+[SD]?\s*\d+)*\s*\]", re.I)
_NUMBER = re.compile(r"\[([1-9][0-9]{0,3})\]")
_MEASUREMENT = re.compile(
    r"(?<![\w.])([+\-−]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+\-]?[0-9]+)?)"
    r"\s*([kM]?Ω|[munµμ]?[VAW]|[kM]?Pa|[kMG]?Hz|k?g|[kcm]?m|m?L|m?s|K|°C|%|"
    r"(?i:ohms?|volts?|amperes?|watts?|pascals?|kelvins?|percent))(?![\w/])"
)
_UNIT_NAMES = {
    "ohm": "Ω", "volt": "V", "ampere": "A", "watt": "W",
    "pascal": "Pa", "kelvin": "K", "percent": "%",
}
_UNIT_PREFIXES = {
    "Ω": {"k": 3, "M": 6}, "V": {"m": -3, "u": -6, "n": -9},
    "A": {"m": -3, "u": -6, "n": -9}, "W": {"m": -3, "u": -6, "n": -9},
    "Pa": {"k": 3, "M": 6}, "Hz": {"k": 3, "M": 6, "G": 9},
    "g": {"k": 3}, "m": {"k": 3, "c": -2, "m": -3},
    "L": {"m": -3}, "s": {"m": -3},
}
_SCALED_UNITS = {prefix + unit: (unit, power) for unit, prefixes in _UNIT_PREFIXES.items()
                 for prefix, power in prefixes.items()}
_PUBLICATIONS = re.compile(
    r"^\s*(?:(?:please|can you|could you)\s+)*(?:find|list|suggest|recommend|show(?: me)?|search(?: for)?|which|what)"
    r"\s+(?:(?:a|an|the|some|recent|latest|most|relevant|peer.reviewed|research|scientific|scholarly|journal|review|\d+)\s+)*"
    r"(?:papers?|publications?|preprints?|articles?|studies|references?)\b\s*(?:(?:on|about|for|of|regarding|discuss|cover)\s+)?",
    re.I,
)
_STOP = frozenset("a an and are as at be by can did do does explain find for from how in is it list me of on or please research show that the their this to was were what when where which who why with".split())
_WORKERS = ThreadPoolExecutor(max_workers=4, thread_name_prefix="medha-web")
_SLOTS = threading.BoundedSemaphore(4)
PUBLIC_QUERY_LIMIT = 600
_DIRECT_QUESTION = re.compile(r"^(?:please\s+)?(?:what|which|why|how|when|where|who|does|do|did|can|could|is|are|"
                              r"find|search|compare|explain|list|summarize)\b", re.I)


def public_research_query(content: str) -> str:
    """For a long prompt, use only an explicit final public research question."""
    if len(content) <= PUBLIC_QUERY_LIMIT:
        return content
    candidate = re.split(r"\n+|(?<=[.!?])\s+", content.strip())[-1].strip()
    if len(candidate) <= PUBLIC_QUERY_LIMIT and _DIRECT_QUESTION.match(candidate):
        return candidate
    return ""


def publication_topic(query: str) -> str | None:
    match = _PUBLICATIONS.match(query)
    return query[match.end():].strip(" ?.!") if match else None


@lru_cache(maxsize=1)
def _web_service() -> SearchService:
    return SearchService()


async def search_web(query: str) -> list[Source]:
    if not _SLOTS.acquire(blocking=False):
        return []
    cancel = threading.Event()
    try:
        future = _WORKERS.submit(_web_service().search, query, "always", cancel)
    except BaseException:
        _SLOTS.release()
        raise
    # A timed-out DNS or socket operation keeps its slot until the thread really exits.
    future.add_done_callback(lambda _: _SLOTS.release())
    try:
        result = await asyncio.wrap_future(future)
        return [{"kind": "web", **source} for source in result.sources]
    finally:
        cancel.set()


def number_sources(documents: list[Source], public: list[Source]) -> list[Source]:
    sources: list[Source] = []
    seen: set[str] = set()
    now = datetime.now(timezone.utc).isoformat()
    for index, row in enumerate([*documents, *public]):
        url = row.get("url", "")
        if not isinstance(url, str) or url in seen:
            continue
        if index < len(documents):
            if not url.startswith("/api/projects/"):
                continue
        else:
            try:
                link = urlsplit(url)
                if link.scheme not in {"https", "http"} or not link.hostname or link.username is not None or link.password is not None:
                    continue
            except ValueError:
                continue
        seen.add(url)
        sources.append({**row, "kind": row.get("kind") or "web", "snippet": str(row.get("snippet", ""))[:1200], "n": len(sources) + 1,
                        "retrieved_at": now})
    return sources


def cited_sources(answer: str, sources: list[Source]) -> list[Source]:
    """Accept only plain numeric citations into this turn's supplied snapshots."""
    if not citations_are_valid(answer, (source["n"] for source in sources)):
        return []
    markers = list(_REFERENCE.finditer(answer))
    if any(not _NUMBER.fullmatch(match.group()) or answer[match.end():].startswith(("(", "[", ":"))
           for match in markers):
        return []
    used = {match.group() for match in markers}
    return [source for source in sources if f"[{source['n']}]" in used]


def _measurements(text: str) -> set[tuple[Decimal, str]]:
    found = set()
    for value, unit in _MEASUREMENT.findall(text):
        unit = _UNIT_NAMES.get(unit.lower().removesuffix("s"), unit).replace("µ", "u").replace("μ", "u")
        base, power = _SCALED_UNITS.get(unit, (unit, 0))
        try:
            number = Decimal(value.replace("−", "-").replace(",", ""))
            sign, digits, exponent = number.as_tuple()
            number = Decimal((sign, digits, exponent + power))
        except InvalidOperation:
            continue
        found.add((number, base))
    return found


def supported_synthesis_sources(answer: str, sources: list[Source]) -> list[Source]:
    """Require recognized measurements and units to occur in the cited passage."""
    used = cited_sources(answer, sources)
    values_by_source = {
        str(source["n"]): _measurements(source.get("title", "") + "\n" + source.get("snippet", ""))
        for source in used
    }
    # Keep markers after sentence punctuation attached to that sentence.
    for statement in re.split(r"\n+|(?<=[.!?])\s+(?!\[)|(?<=\])\s+(?!\[)", answer):
        values = _measurements(statement)
        if values:
            supported = set().union(*(values_by_source.get(n, set()) for n in _NUMBER.findall(statement)))
            if not values <= supported:
                return []
    return used


_IDENTIFIER = re.compile(r"\b([a-zA-Z][a-zA-Z0-9]{1,30})[-‐‑–](\d[\w-]{0,24})\b")
_PRIVATE_RECORD = re.compile(
    r"\b(?:my|our)\s+(?:unpublished|unshared|private|uploaded|attached)\b|"
    r"\b(?:my|our|the attached|the uploaded)\s+(?:lab(?:oratory)?\s+)?"
    r"(?:notebook|spreadsheet|measurements?|lab notes|data ?set)\b|"
    r"\b(?:did\s+(?:I|we)\s+(?:record|measure|observe)|(?:I|we)\s+(?:recorded|measured|observed))\b", re.I)
_UNAVAILABLE_RECORD = re.compile(
    r"\b(?:undocumented|unpublished|unshared|unreleased|confidential|private|internal)\s+"
    r"(?:[\w-]+\s+){0,3}(?:experiment|trial|run|sample|prototype|rig|measurement|dataset|record|log|report|test)\b", re.I)


def asks_for_private_record(query: str) -> bool:
    """Public sources cannot establish what a user actually measured or wrote."""
    observation = _UNAVAILABLE_RECORD.search(query) and re.search(
        r"\b(?:what|which|how (?:much|many|long|fast))\b.{0,100}\b(?:did|was|were|had|measured|recorded|observed)\b",
        query, re.I,
    )
    return bool(_PRIVATE_RECORD.search(query) or observation) and not re.search(
        r"\b(?:find|search|compare|recommend|suggest)\b.{0,90}\b(?:papers?|publications?|literature|public sources)\b",
        query, re.I,
    )


def matching_evidence(question: str, sources: list[Source]) -> list[Source]:
    """Respect requested identities before an extract or synthesized draft uses the records."""
    exact_title = re.search(r'\b(?:exact title|titled|entitled)\s+["“]([^"”]{2,300})["”]', question, re.I)
    if exact_title and publication_topic(question) is not None:
        title = " ".join(exact_title[1].casefold().split())
        sources = [s for s in sources if " ".join(s["title"].casefold().split()) == title]
    identifiers = set(_IDENTIFIER.findall(question))
    if not identifiers:
        return sources
    matched: set[int] = set()
    for prefix, suffix in identifiers:
        # Publishers use different hyphens or a space for the same identifier.
        pattern = re.compile(r"(?<!\w)" + re.escape(prefix) + r"[-‐‑– ]?" + re.escape(suffix) + r"(?!\w)", re.I)
        found = {source["n"] for source in sources if pattern.search(source["title"] + " " + source["snippet"])}
        if not found:
            return []
        matched.update(found)
    return [source for source in sources if source["n"] in matched]


def extract_answer(query: str, sources: list[Source]) -> str:
    # Rank individual sentences. A publisher's own reference numbers cannot become Medha citations.
    passages = []
    topic = publication_topic(query)
    if topic is not None:
        terms = " ".join(word for word in re.findall(r"\w+", topic.casefold()) if word not in _STOP)
        titles = [Passage(s["n"], s["title"], s["url"], s["title"]) for s in sources
                  if s["kind"] in {"academic", "preprint"} and not _REFERENCE.search(s["title"])]
        results = [f"{p.title} [{p.source_number}]" for score, p in rank_passages(terms, titles, limit=5) if score > 0]
        return "\n\n".join(results) or "I couldn't verify matching publications in the available catalogues."
    query_terms = " ".join(term for term in re.findall(r"\w+", query.casefold()) if term not in _STOP)
    introductions: list[Passage] = []
    subjects: set[int] = set()
    for source in sources:
        passage = Passage(source["n"], source["title"], source["url"], source["snippet"])
        sentences = sentence_candidates(passage) or [passage.text.strip()]
        if source.get("matched_topic") and source["kind"] == "encyclopedia" and sentences:
            # An opening definition often names the subject before explaining
            # the mechanism. Preserve consecutive complete sentences as one quote.
            lead = ""
            for sentence in sentences[:5]:
                joined = (lead + " " + sentence).strip()
                if _REFERENCE.search(sentence) or joined not in passage.text or (lead and len(joined) > 650):
                    break
                lead = joined
            if lead:
                introductions.append(Passage(passage.source_number, passage.title, passage.url, lead))
                topic_pattern = re.escape(source["matched_topic"].casefold())
                if re.search(r"\b(?:is|are|does|do|did|was|were|role of|purpose of)\s+(?:(?:a|an|the)\s+)?"
                             + topic_pattern + r"(?!\w)", query.casefold().replace("’", "'")):
                    subjects.add(passage.source_number)
        for sentence in sentences:
            if not _REFERENCE.search(sentence):
                passages.append(Passage(passage.source_number, passage.title, passage.url, sentence))
    chosen: list[str] = []
    seen: set[str] = set()
    if query_terms and introductions and not any(s["kind"] == "project file" for s in sources):
        named = [p for p in introductions if p.source_number in subjects]
        best_score, first = rank_passages(query_terms, named or introductions, limit=1)[0]
        if best_score > 0:
            chosen.append(f"{first.text} [{first.source_number}]")
            seen.update(sentence_candidates(first) or [first.text])
    for score, passage in rank_passages(query_terms, passages, limit=len(passages)):
        if score <= 0 or passage.text in seen:
            continue
        seen.add(passage.text)
        chosen.append(f"{passage.text} [{passage.source_number}]")
        if len(chosen) == 3:
            break
    return "\n\n".join(chosen) or ABSTENTION
