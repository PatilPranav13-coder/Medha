"""Source snapshots and answer validation shared by send, resend and regenerate."""
from __future__ import annotations

import asyncio
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

from sqlalchemy.orm import Session

from app.agent.service import clean
from app.services.citation_spans import identifiers, intact_bindings
from websearch.answer import citations_are_valid
from websearch.providers import public_source_host
from websearch.ranking import SENTENCE_RE, Passage, rank_passages, sentence_candidates
from websearch.service import SearchService

Source = dict[str, Any]
NO_PUBLICATIONS = "I couldn't verify matching publications in the available catalogues."
ABSTENTION = "I don't know from the available sources. Try a more specific question or add a relevant project document."
_REFERENCE = re.compile(r"\[\s*[SD]?\s*\d+(?:[\s,;–-]+[SD]?\s*\d+)*\s*\]", re.I)
_NUMBER = re.compile(r"\[([1-9][0-9]{0,3})\]")
_PUBLICATIONS = re.compile(
    r"^\s*(?:(?:please|can you|could you)\s+)*(?:find|list|suggest|recommend|show(?: me)?|search(?: for)?|which|what)"
    r"\s+(?:(?:a|an|the|some|recent|latest|most|relevant|peer.reviewed|research|scientific|scholarly|journal|review|\d+)\s+)*"
    r"(?:(?P<pubmed>pubmed)\s+)?(?:papers?|publications?|preprints?|articles?|studies|references?)\b\s*(?:(?:on|about|for|of|regarding|discuss|cover)\s+)?",
    re.I,
)
_STOP = frozenset("a an and are as at be by can did do does explain find for from how in is it list me of on or please research show that the their this to was were what when where which who why with".split())
_WORKERS = ThreadPoolExecutor(max_workers=4, thread_name_prefix="medha-web")
_SLOTS = threading.BoundedSemaphore(4)


def publication_topic(query: str) -> str | None:
    match = _PUBLICATIONS.match(query)
    return query[match.end():].strip(" ?.!") if match else None


def pubmed_topic(query: str) -> str | None:
    """Require the catalogue in the request prefix, never a hit inside a title."""
    match = _PUBLICATIONS.match(query)
    if match and match["pubmed"]:
        return query[match.end():].strip(" ?.!")
    return None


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
        elif not public_source_host(url):
            continue
        seen.add(url)
        # Evidence offsets are issued only after the final answer has been checked.
        row = {k: v for k, v in row.items() if k not in {"evidence_spans", "evidence_digest"}}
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
    selected = [source for source in sources if f"[{source['n']}]" in used]
    return selected if intact_bindings(answer, selected) else []


_PRIVATE_RECORD = re.compile(
    r"\b(?:my|our)\s+(?:unpublished|unshared|private|uploaded|attached)\b|"
    r"\b(?:my|our|the attached|the uploaded)\s+(?:lab(?:oratory)?\s+)?"
    r"(?:notebook|spreadsheet|measurements?|lab notes|data ?set)\b|"
    r"\b(?:did\s+(?:I|we)\s+(?:record|measure|observe)|(?:I|we)\s+(?:recorded|measured|observed))\b", re.I)
_UNAVAILABLE_RECORD = re.compile(
    r"\b(?:undocumented|unpublished|unshared|unreleased|confidential|private|internal)\s+"
    r"(?:[\w-]+\s+){0,3}(?:experiment|trial|run|sample|prototype|rig|measurement|dataset|record|log|report|test)\b", re.I)


def private_catalogue_query(query: str) -> bool:
    # A user can accidentally paste a memory directive or unpublished lab
    # identifiers in a public search. A public catalogue cannot resolve those.
    return bool(_PRIVATE_RECORD.search(query) or _UNAVAILABLE_RECORD.search(query) or re.search(
        r"\b(?:my|our)\s+(?:patient|client|customer|research subject|private file)\b|"
        r"^\s*(?:please[,\s]+)?remember\b|\b(?:password|api[ _-]?key|secret key|access token)\b",
        query, re.I,
    ))


def blocked_public_query(db: Session, content: str) -> bool:
    """Check the raw request and the topic a publication provider would receive."""
    # A prefix such as "Find papers on" can hide a leading memory command.
    # Evaluate before any outbound lookup, including optional embedding calls.
    topic = publication_topic(content)
    queries = [content, topic] if topic else [content]
    return any(private_catalogue_query(query) for query in queries) or clean(db, queries) != queries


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
    topic = publication_topic(question)
    if exact_title and topic is not None:
        title = " ".join(exact_title[1].casefold().split())
        sources = [s for s in sources if " ".join(s["title"].casefold().split()) == title]
    elif topic:
        # Ranking alone will score a shared word such as "cells" even when
        # the rest of the title describes an unrelated field. Keep exact
        # single-term searches and ask for more overlap on longer topics.
        terms = set(re.findall(r"\w+", topic.casefold())) - _STOP
        if len(terms) >= 3:
            sources = [s for s in sources if len(terms.intersection(re.findall(r"\w+", s["title"].casefold()))) >= 2]
    requested = identifiers(question)
    if not requested:
        return sources
    matched: set[int] = set()
    for pattern in requested:
        found = {source["n"] for source in sources if pattern.search(source["title"] + " " + source["snippet"])}
        if not found:
            return []
        matched.update(found)
    return [source for source in sources if source["n"] in matched]


def extract_answer(query: str, sources: list[Source]) -> str:
    # Rank individual sentences. A publisher's own reference numbers cannot become Nivaru citations.
    passages = []
    topic = publication_topic(query)
    if topic is not None:
        terms = " ".join(word for word in re.findall(r"\w+", topic.casefold()) if word not in _STOP)
        titles = [Passage(s["n"], s["title"], s["url"], s["title"]) for s in sources
                  if s["kind"] in {"academic", "preprint"} and not _REFERENCE.search(s["title"])]
        results = [f"{p.title} [{p.source_number}]" for score, p in rank_passages(terms, titles, limit=5) if score > 0]
        return "\n\n".join(results) or NO_PUBLICATIONS
    query_terms = " ".join(term for term in re.findall(r"\w+", query.casefold()) if term not in _STOP)
    requested = identifiers(query)
    introductions: list[Passage] = []
    subjects: set[int] = set()
    for source in sources:
        passage = Passage(source["n"], source["title"], source["url"], source["snippet"])
        sentences = sentence_candidates(passage)
        if not sentences:
            # Never merge a short, unrelated reading with the requested identifier.
            sentences = [s.strip() for s in SENTENCE_RE.split(passage.text) if s.strip()]
        if not requested and source.get("matched_topic") and source["kind"] == "encyclopedia" and sentences:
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
            if requested and not any(pattern.search(sentence) for pattern in requested):
                continue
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
