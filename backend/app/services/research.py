"""Public Research chat shares the Papers catalogue's DOI normalization and provider policies."""
from __future__ import annotations

import re
import threading
import time
from urllib.parse import urlsplit
from xml.etree import ElementTree

import httpx

from app.core.config import settings
from app.services.papers import discover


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
        date = entry.findtext(_ATOM + "published", "")[:10]
        authors = [a.findtext(_ATOM + "name", "")[:120] for a in entry.findall(_ATOM + "author")[:8]]
        sources.append({"kind": "preprint", "title": title[:500], "url": "https://arxiv.org" + link.path,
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


async def search_academic(query: str, limit: int = 6) -> list[dict[str, str]]:
    if not query.strip():
        return []
    async with httpx.AsyncClient(timeout=7.0, follow_redirects=False, trust_env=False,
                                 headers={"User-Agent": "NivaruResearch/2.0 (scholarly metadata lookup)"}) as client:
        result = await discover(client, query[:300], limit, openalex=settings.openalex_enabled,
                                openalex_key=settings.openalex_api_key, semantic_key=settings.semantic_scholar_api_key)
    return [{"title": paper.title, "url": paper.sources[0].url, "authors": ", ".join(paper.authors),
             "year": str(paper.year or ""), "venue": paper.venue, "snippet": paper.abstract[:1200],
             "kind": "academic", "published": paper.published or str(paper.year or "")} for paper in result.papers]
