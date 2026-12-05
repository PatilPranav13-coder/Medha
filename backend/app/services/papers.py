"""Normalise scholarly metadata without claiming that a paper's text was read."""
from __future__ import annotations

import asyncio
import hashlib
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Literal
from urllib.parse import quote, unquote, urlsplit

import httpx
from pydantic import BaseModel, Field, field_validator
from websearch.ranking import extract_html

Provider = Literal["crossref", "openalex", "semantic_scholar"]
ProviderStatus = Literal["ok", "unavailable", "disabled"]


def normalize_doi(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    doi = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", value.strip(), flags=re.I)
    doi = unquote(doi).casefold()
    return doi if len(doi) <= 255 and re.fullmatch(r"10\.\d{4,9}/[^\s\x00-\x1f\x7f]+", doi) else None


def safe_https(value: object) -> str | None:
    if not isinstance(value, str) or len(value) > 1200 or re.search(r"[\s\x00-\x1f\x7f\\]", value):
        return None
    try:
        url = urlsplit(value)
    except ValueError:
        return None
    return value if url.scheme == "https" and url.hostname and not url.username and not url.password else None


def doi_url(doi: str) -> str:
    return "https://doi.org/" + quote(doi, safe="/:;()")


class PaperSource(BaseModel):
    provider: Provider
    external_id: str = Field(min_length=1, max_length=255)
    url: str = Field(max_length=1200)

    @field_validator("url")
    @classmethod
    def secure_url(cls, value: str) -> str:
        if safe_https(value) is None:
            raise ValueError("Expected a valid HTTPS URL.")
        return value


class Paper(BaseModel):
    title: str = Field(min_length=1, max_length=500)
    doi: str | None = Field(default=None, max_length=255)
    authors: list[str] = Field(default_factory=list, max_length=12)
    year: int | None = Field(default=None, ge=1000, le=2100)
    published: str = Field(default="", max_length=10)
    venue: str = Field(default="", max_length=250)
    abstract: str = Field(default="", max_length=4000)
    sources: list[PaperSource] = Field(min_length=1, max_length=12)

    @field_validator("doi")
    @classmethod
    def canonicalize_doi(cls, value: str | None) -> str | None:
        doi = normalize_doi(value)
        if value is not None and doi is None:
            raise ValueError("Invalid DOI.")
        return doi

    @field_validator("authors")
    @classmethod
    def bounded_authors(cls, values: list[str]) -> list[str]:
        if any(len(value) > 150 for value in values):
            raise ValueError("Author name is too long.")
        return values


class SearchResult(BaseModel):
    papers: list[Paper]
    providers: dict[Provider, ProviderStatus]


def _obj(x: object) -> dict:
    return x if isinstance(x, dict) else {}


def _arr(x: object) -> list:
    return x if isinstance(x, list) else []


def _txt(x: object, length: int) -> str:
    return " ".join(x.split())[:length] if isinstance(x, str) else ""


def _first(x: object) -> object:
    return next(iter(_arr(x)), None)


def _year(value: object) -> int | None:
    return value if type(value) is int and 1000 <= value <= 2100 else None


def _make_paper(
    provider: Provider, external_id: str, title: object, doi: str | None, url: str | None,
    authors: list[str], year: object, venue: object = "", abstract: object = "",
) -> Paper | None:
    name = _txt(title, 500)
    if not (name and external_id and url):
        return None
    return Paper(
        title=name, doi=doi, authors=[x for x in authors if x][:12], year=_year(year),
        venue=_txt(venue, 250), abstract=_txt(abstract, 4000),
        sources=[PaperSource(provider=provider, external_id=external_id[:255], url=url)],
    )


def _crossref(item: dict) -> Paper | None:
    doi = normalize_doi(item.get("DOI"))
    url = doi_url(doi) if doi else safe_https(item.get("URL"))
    authors = [
        _txt(" ".join((_txt(_obj(a).get("given"), 100), _txt(_obj(a).get("family"), 100))), 150)
        for a in _arr(item.get("author"))[:12]
    ]
    parts = _arr(_first(_obj(item.get("published")).get("date-parts")))
    year = _first(parts)
    abstract = item.get("abstract")
    excerpt = extract_html(abstract[:24000])[0] if isinstance(abstract, str) else ""
    paper = _make_paper("crossref", doi or url or "", _first(item.get("title")), doi, url,
                        authors, year, _first(item.get("container-title")), excerpt)
    if paper and paper.year and 1 <= len(parts) <= 3 and all(type(part) is int for part in parts):
        try:
            known = date(parts[0], parts[1] if len(parts) > 1 else 1, parts[2] if len(parts) > 2 else 1).isoformat()
            paper.published = known[:(4, 7, 10)[len(parts) - 1]]
        except ValueError:
            pass
    return paper


def _openalex(item: dict) -> Paper | None:
    work_url = safe_https(item.get("id"))
    if not work_url or not re.fullmatch(r"https://openalex\.org/W\d+", work_url):
        return None
    doi = normalize_doi(item.get("doi"))
    authors = [
        _txt(_obj(_obj(a).get("author")).get("display_name"), 150)
        for a in _arr(item.get("authorships"))[:12]
    ]
    venue = _obj(_obj(item.get("primary_location")).get("source")).get("display_name")
    return _make_paper("openalex", work_url.rsplit("/", 1)[1], item.get("title"), doi, work_url,
                       authors, item.get("publication_year"), venue)


def _semantic_scholar(item: dict) -> Paper | None:
    ident = _txt(item.get("paperId"), 100)
    if not re.fullmatch(r"[0-9a-fA-F]{40}", ident):
        return None
    doi = normalize_doi(_obj(item.get("externalIds")).get("DOI"))
    url = "https://www.semanticscholar.org/paper/" + ident
    authors = [_txt(_obj(a).get("name"), 150) for a in _arr(item.get("authors"))[:12]]
    return _make_paper("semantic_scholar", ident, item.get("title"), doi, url,
                       authors, item.get("year"), item.get("venue"), item.get("abstract"))


def _fold(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"[^\W_]+", normalized))


def _metadata_key(paper: Paper) -> tuple[str, int, str] | None:
    # No fuzzy title-only merging: preprints and later versions may be distinct.
    if not paper.year or not paper.authors:
        return None
    title, author = _fold(paper.title), _fold(paper.authors[0])
    return (title, paper.year, author) if title and author else None


def paper_key(paper: Paper) -> str:
    first = paper.sources[0]
    identity = "doi:" + paper.doi if paper.doi else f"{first.provider}:{first.external_id}"
    return hashlib.sha256(identity.encode()).hexdigest()


def merge_papers(papers: list[Paper], limit: int) -> list[Paper]:
    merged: list[Paper] = []
    for paper in papers:
        ids = {(r.provider, r.external_id) for r in paper.sources}
        # Prefer a directly shared DOI/provider identifier to any metadata match.
        match = next((i for i, old in enumerate(merged) if
                      (paper.doi and paper.doi == old.doi)
                      or (not (old.doi and paper.doi and old.doi != paper.doi)
                          and any((ref.provider, ref.external_id) in ids for ref in old.sources))), None)
        key = _metadata_key(paper)
        if match is None and key:
            candidates = [
                i for i, old in enumerate(merged)
                if _metadata_key(old) == key and (not old.doi or not paper.doi)
            ]
            match = candidates[0] if len(candidates) == 1 else None
        if match is None:
            merged.append(paper)
            continue
        old = merged[match]
        merged[match] = old.model_copy(update={
            "doi": old.doi or paper.doi, "authors": old.authors or paper.authors,
            "year": old.year or paper.year, "venue": old.venue or paper.venue,
            "published": old.published or paper.published,
            "abstract": max((old.abstract, paper.abstract), key=len),
            "sources": (old.sources + [
                ref for ref in paper.sources if (ref.provider, ref.external_id)
                not in {(x.provider, x.external_id) for x in old.sources}
            ])[:12],
        })
    return merged[:limit]


@dataclass(frozen=True)
class AcademicSource:
    name: Provider
    url: str
    params: dict[str, str | int]
    unpack: Callable[[dict], object]
    parse: Callable[[dict], Paper | None]
    headers: dict[str, str] | None = None


async def _lookup(client: httpx.AsyncClient, source: AcademicSource, limit: int) -> tuple[ProviderStatus, list[Paper]]:
    try:
        response = await client.get(source.url, params=source.params, headers=source.headers)
        response.raise_for_status()
        rows = source.unpack(_obj(response.json()))
        if not isinstance(rows, list):
            return "unavailable", []
        return "ok", [paper for row in rows[:limit] if (paper := source.parse(_obj(row))) is not None]
    except (httpx.HTTPError, ValueError):
        return "unavailable", []


async def discover(
    client: httpx.AsyncClient, query: str, limit: int, *,
    openalex: bool = False, openalex_key: str = "", semantic_key: str = "",
) -> SearchResult:
    statuses: dict[Provider, ProviderStatus] = {
        "crossref": "unavailable", "openalex": "disabled", "semantic_scholar": "disabled",
    }
    sources = [AcademicSource(
        "crossref", "https://api.crossref.org/works",
        {"query.bibliographic": query, "rows": limit, "select": "DOI,title,author,published,URL,container-title,abstract"},
        lambda body: _obj(body.get("message")).get("items"), _crossref,
    )]
    if openalex:
        sources.append(AcademicSource(
            "openalex", "https://api.openalex.org/works",
            {"search": query, "per_page": limit, "select": "id,doi,title,publication_year,authorships,primary_location"},
            lambda body: body.get("results"), _openalex,
            {"Authorization": f"Bearer {openalex_key}"} if openalex_key else None,
        ))
    if semantic_key:
        sources.append(AcademicSource(
            "semantic_scholar", "https://api.semanticscholar.org/graph/v1/paper/search",
            {"query": query, "limit": limit, "fields": "title,year,authors,venue,abstract,externalIds"},
            lambda body: body.get("data"), _semantic_scholar, {"x-api-key": semantic_key},
        ))
    results = await asyncio.gather(*(_lookup(client, src, limit) for src in sources))
    for source, (status, _) in zip(sources, results):
        statuses[source.name] = status
    # Interleave provider ranks so a provider does not monopolise the first page.
    candidates = [rows[i] for i in range(limit) for _, rows in results if i < len(rows)]
    return SearchResult(papers=merge_papers(candidates, limit), providers=statuses)


def ris_text(papers: list[Paper]) -> str:
    entries = []
    for paper in papers:
        rows = [("TY", "GEN"), ("TI", paper.title)]
        rows += [("AU", author) for author in paper.authors]
        if paper.year is not None:
            rows.append(("PY", str(paper.year)))
        if paper.venue:
            rows.append(("T2", paper.venue))
        if paper.doi:
            rows.append(("DO", paper.doi))
        rows.extend([("UR", doi_url(paper.doi) if paper.doi else paper.sources[0].url), ("ER", "")])
        entries.append("\r\n".join(f"{tag}  - {_txt(value, 1500)}" for tag, value in rows))
    return "\r\n\r\n".join(entries) + ("\r\n" if entries else "")
