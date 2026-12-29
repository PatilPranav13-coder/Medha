"""Opt-in PubMed catalogue search through the two fixed NCBI E-utilities."""
from __future__ import annotations

import asyncio
import json
import re
from asyncio import sleep
from contextlib import aclosing
from threading import Lock
from time import monotonic
from typing import Literal

import httpx

from app.services.papers import (
    Paper, ProviderStatus, _arr, _make_paper, _obj, _txt, normalize_doi, publication_date,
)
from websearch.ranking import extract_html

_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
_MAX_BYTES = 512 * 1024
_TIMEOUT = 6.5
_MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
_PMID = re.compile(r"[1-9][0-9]{0,8}")
# NCBI permits three requests per second per IP without an API key. Share the
# budget across event loops in this process and shed load instead of queuing.
_SLOT = Lock()
_SPACING = 0.35
_next_request = 0.0


def valid_email(value: str) -> bool:
    """The operator contact is supplied by deployment settings, never a chat."""
    local, _, domain = value.partition("@")
    if len(value) > 254 or len(local) > 64 or not re.fullmatch(r"[A-Za-z0-9_%+-]+(?:\.[A-Za-z0-9_%+-]+)*", local):
        return False
    labels = domain.split(".")
    return (len(labels) >= 2 and re.fullmatch(r"[A-Za-z]{2,63}", labels[-1]) is not None
            and all(re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", part) for part in labels[:-1]))


async def _post(
    client: httpx.AsyncClient, endpoint: Literal["esearch", "esummary"], email: str, **fields: str,
) -> dict:
    global _next_request
    delay = _next_request - monotonic()
    if delay > 0:
        await sleep(delay)
    # Building a fresh POST keeps search text and contact out of URLs, and
    # prevents other catalogues' default headers, cookies or keys carrying over.
    request = httpx.Request(
        "POST", f"{_BASE}{endpoint}.fcgi",
        data={"db": "pubmed", "retmode": "json", "tool": "medha", "email": email, **fields},
        headers={"User-Agent": "MedhaResearch/2.0 (PubMed metadata)", "Accept-Encoding": "identity"},
    )
    try:
        response = await client.send(request, auth=None, stream=True, follow_redirects=False)
        async with aclosing(response):
            if (response.status_code != 200 or response.headers.get("content-encoding", "identity").lower() != "identity"
                    or response.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json"):
                raise ValueError
            size = response.headers.get("content-length")
            if size is not None and (not size.isdigit() or int(size) > _MAX_BYTES):
                raise ValueError
            raw = bytearray()
            async for part in response.aiter_bytes(chunk_size=16384):
                if len(raw) + len(part) > _MAX_BYTES:
                    raise ValueError
                raw.extend(part)
    finally:
        # Failed and cancelled calls consume quota too.
        _next_request = monotonic() + _SPACING
    data = json.loads(raw)
    if not isinstance(data, dict) or "error" in data or "ERROR" in data:
        raise ValueError
    return data


def _published(value: object) -> str:
    # ESummary's sortpubdate may fill in missing components. Use only the
    # supplied publication fields and preserve their actual precision.
    if not isinstance(value, str):
        return ""
    if known := publication_date(value):
        return known
    parts = re.fullmatch(r"([0-9]{4}) ([A-Za-z]{3})(?: ([0-9]{1,2}))?", value)
    if parts and parts[2].lower() in _MONTHS:
        stamp = f"{parts[1]}-{_MONTHS.index(parts[2].lower()) + 1:02d}"
        if parts[3]:
            stamp += "-" + parts[3].zfill(2)
        return publication_date(stamp)
    # Seasons and ranges such as "2022 Jan-Feb" establish only the year.
    return publication_date(value[:4]) if value[4:5] == " " else ""


def _paper(pmid: str, record: dict) -> Paper | None:
    if record.get("uid") != pmid or "error" in record:
        return None
    doi = None
    for entry in _arr(record.get("articleids")):
        item = _obj(entry)
        if item.get("idtype") == "pubmed" and item.get("value") != pmid:
            return None
        if item.get("idtype") == "doi":
            doi = doi or normalize_doi(item.get("value"))
    doi = doi or normalize_doi(record.get("elocationid"))
    authors = [_txt(_obj(a).get("name"), 150) for a in _arr(record.get("authors"))[:12]]
    # Summaries are bibliographic metadata. Never fabricate a passage from
    # the title or from a response field masquerading as an abstract.
    published = _published(record.get("pubdate")) or _published(record.get("epubdate"))
    try:
        title = extract_html(_txt(record.get("title"), 2000))[0]
    except (AssertionError, ValueError):
        # HTMLParser rejects malformed declarations on some Python releases.
        return None
    return _make_paper(
        "pubmed", pmid, title, doi, f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        authors, None, record.get("fulljournalname") or record.get("source"),
        published=published, labels=_arr(record.get("pubtype")),
    )


async def lookup(
    client: httpx.AsyncClient, query: str, limit: int, email: str,
) -> tuple[ProviderStatus, list[Paper]]:
    """Batch the second request and keep the original relevance ordering."""
    if not valid_email(email) or not query.strip() or len(query) > 300 or not 1 <= limit <= 20:
        return "unavailable", []
    if not _SLOT.acquire(blocking=False):
        return "unavailable", []
    try:
        async with asyncio.timeout(_TIMEOUT):
            data = await _post(client, "esearch", email, term=query, retmax=str(limit), sort="relevance")
            result = _obj(data.get("esearchresult"))
            ids = result.get("idlist")
            if not isinstance(ids, list) or "ERROR" in result or "error" in result:
                return "unavailable", []
            if not ids:
                return "ok", []
            pmids = list(dict.fromkeys(i for i in ids[:limit] if isinstance(i, str) and _PMID.fullmatch(i)))
            if not pmids:
                return "unavailable", []
            summaries = await _post(client, "esummary", email, id=",".join(pmids))
            rows = _obj(summaries.get("result"))
            if "error" in rows or "ERROR" in rows:
                return "unavailable", []
            papers = []
            for pmid in pmids:
                try:
                    paper = _paper(pmid, _obj(rows.get(pmid)))
                except ValueError:
                    continue
                if paper is not None:
                    papers.append(paper)
            return ("ok", papers) if papers else ("unavailable", [])
    except (TimeoutError, httpx.HTTPError, ValueError, RecursionError):
        return "unavailable", []
    finally:
        _SLOT.release()
