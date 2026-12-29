"""Public Research chat shares the Papers catalogue's DOI normalization and provider policies."""
from __future__ import annotations

import re
import threading
import time
from urllib.parse import urlsplit
from xml.etree import ElementTree

import httpx

from app.core.config import settings
from app.services import pubmed
from app.services.papers import Paper, ProviderStatus, discover, publication_date


_ARXIV_LOCK = threading.Lock()
_next_arxiv_request = 0.0
_ATOM = "{http://www.w3.org/2005/Atom}"


def _parse_preprints(raw: bytes) -> list[dict[str, str]]:
    xml = raw.decode("utf-8-sig")
    if "<!DOCTYPE" in xml.upper() or "<!ENTITY" in xml.upper() or "\x00" in xml:
        return []
    entries = ElementTree.fromstring(xml).findall(_ATOM + "entry")
    sources = []
    for entry in entries[:6]:
        link = urlsplit(entry.findtext(_ATOM + "id", ""))
        if link.hostname != "arxiv.org" or not re.fullmatch(r"/abs/(?:[a-z.-]+/)?[0-9.]+(?:v[0-9]+)?", link.path):
            continue
        title = " ".join(entry.findtext(_ATOM + "title", "").split())
        if not title:
            continue
        date = publication_date(entry.findtext(_ATOM + "published", "")[:10])
        authors = [a.findtext(_ATOM + "name", "")[:120] for a in entry.findall(_ATOM + "author")[:8]]
        sources.append({"kind": "preprint", "publication_type": "preprint", "provider": "arxiv", "title": title[:500], "url": "https://arxiv.org" + link.path,
                        "snippet": " ".join(entry.findtext(_ATOM + "summary", "").split())[:1200],
                        "authors": ", ".join(authors), "year": date[:4], "published": date, "venue": "arXiv"})
    return sources


async def search_preprints(topic: str) -> list[dict[str, str]]:
    """Read a bounded Atom feed. arXiv asks clients to space requests by three seconds."""
    global _next_arxiv_request
    terms = re.findall(r"\w+", topic)[:8]
    if not terms or not _ARXIV_LOCK.acquire(blocking=False):
        return []
    try:
        if time.monotonic() < _next_arxiv_request:
            return []
        params = {"search_query": " AND ".join(f'all:"{term[:80]}"' for term in terms), "max_results": 6}
        try:
            async with httpx.AsyncClient(timeout=5, follow_redirects=False, trust_env=False) as client:
                async with client.stream("GET", "https://export.arxiv.org/api/query", params=params,
                                         headers={"User-Agent": "NivaruResearch/2.0", "Accept-Encoding": "identity"}) as res:
                    if res.status_code != 200 or res.headers.get("Content-Encoding", "identity").lower() != "identity":
                        return []
                    raw = bytearray()
                    async for part in res.aiter_bytes(chunk_size=16384):
                        if len(raw) + len(part) > 256 * 1024:
                            return []
                        raw.extend(part)
            return _parse_preprints(bytes(raw))
        finally:
            _next_arxiv_request = time.monotonic() + 3
    except (httpx.HTTPError, ValueError, ElementTree.ParseError):
        return []
    finally:
        _ARXIV_LOCK.release()


def _academic_sources(papers: list[Paper]) -> list[dict[str, str | bool]]:
    sources = []
    for paper in papers:
        if paper.publication_type in {"withdrawn", "conflicting"}:
            continue
        # The longest abstract can come from a different catalogue than
        # the first DOI match. Link the exact source of the quoted text.
        ref = paper.sources[paper.abstract_source_index]
        sources.append({
            "title": paper.title, "url": ref.url, "provider": ref.provider, "authors": ", ".join(paper.authors),
            "year": str(paper.year or ""), "venue": paper.venue, "snippet": paper.abstract[:1200],
            "kind": "academic", "published": paper.published or str(paper.year or ""),
            "publication_type": paper.publication_type, "publication_date_conflict": paper.publication_date_conflict,
        })
    return sources


async def search_pubmed(topic: str) -> tuple[ProviderStatus, list[dict[str, str | bool]]]:
    """A named catalogue request must never fall back to unrelated services."""
    if not settings.pubmed_enabled:
        return "disabled", []
    async with httpx.AsyncClient(timeout=6.5, follow_redirects=False, trust_env=False) as client:
        status, papers = await pubmed.lookup(client, topic, 6, settings.pubmed_email)
    return status, _academic_sources(papers)


async def search_academic(query: str, limit: int = 6) -> list[dict[str, str | bool]]:
    if not query.strip():
        return []
    async with httpx.AsyncClient(timeout=7.0, follow_redirects=False, trust_env=False,
                                 headers={"User-Agent": "NivaruResearch/2.0 (scholarly metadata lookup)"}) as client:
        result = await discover(client, query[:300], limit, openalex=settings.openalex_enabled,
                                openalex_key=settings.openalex_api_key, semantic_key=settings.semantic_scholar_api_key)
    return _academic_sources(result.papers)
