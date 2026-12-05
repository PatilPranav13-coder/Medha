"""Source snapshots and answer validation shared by send, resend and regenerate."""
from __future__ import annotations

import asyncio
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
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
_PUBLICATIONS = re.compile(
    r"^\s*(?:(?:please|can you|could you)\s+)*(?:find|list|suggest|recommend|show(?: me)?|search(?: for)?|which|what)"
    r"\s+(?:(?:a|an|the|some|recent|latest|most|relevant|peer.reviewed|research|scientific|scholarly|journal|review|\d+)\s+)*"
    r"(?:papers?|publications?|preprints?|articles?|studies|references?)\b\s*(?:(?:on|about|for|of|regarding|discuss|cover)\s+)?",
    re.I,
)
_STOP = frozenset("a an and are as at be by can did do does explain find for from how in is it list me of on or please research show that the their this to was were what when where which who why with".split())
_WORKERS = ThreadPoolExecutor(max_workers=4, thread_name_prefix="medha-web")
_SLOTS = threading.BoundedSemaphore(4)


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
        return [{**source, "kind": "web"} for source in result.sources]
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
    for source in sources:
        passage = Passage(source["n"], source["title"], source["url"], source["snippet"])
        sentences = sentence_candidates(passage) or [passage.text.strip()]
        for sentence in sentences:
            if not _REFERENCE.search(sentence):
                passages.append(Passage(passage.source_number, passage.title, passage.url, sentence))
    chosen: list[str] = []
    seen: set[str] = set()
    for score, passage in rank_passages(query_terms, passages, limit=len(passages)):
        if score <= 0 or passage.text in seen:
            continue
        seen.add(passage.text)
        chosen.append(f"{passage.text} [{passage.source_number}]")
        if len(chosen) == 3:
            break
    return "\n\n".join(chosen) or ABSTENTION
