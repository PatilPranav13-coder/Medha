"""Normalise scholarly metadata without claiming that a paper's text was read."""
from __future__ import annotations

import asyncio
import hashlib
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Literal
from urllib.parse import quote, unquote

import httpx
from pydantic import BaseModel, Field, field_validator, model_validator
from websearch.providers import public_source_host
from websearch.ranking import extract_html

Provider = Literal["crossref", "openalex", "semantic_scholar", "pubmed"]
PublicationType = Literal["unknown", "preprint", "review", "original", "commentary", "withdrawn", "conflicting"]
ProviderStatus = Literal["ok", "unavailable", "disabled"]


def normalize_doi(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    doi = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", value.strip(), flags=re.I)
    doi = unquote(doi).casefold()
    return doi if len(doi) <= 255 and re.fullmatch(r"10\.\d{4,9}/[^\s\x00-\x1f\x7f]+", doi) else None


def safe_https(value: object) -> str | None:
    if not isinstance(value, str) or len(value) > 1200 or not value.lower().startswith("https://"):
        return None
    return value if public_source_host(value) else None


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

    @model_validator(mode="after")
    def match_pubmed_id(self) -> PaperSource:
        if self.provider == "pubmed" and (
            not re.fullmatch(r"[1-9][0-9]{0,8}", self.external_id)
            or self.url != f"https://pubmed.ncbi.nlm.nih.gov/{self.external_id}/"
        ):
            raise ValueError("PubMed metadata must link to the cited PMID.")
        return self


class Paper(BaseModel):
    title: str = Field(min_length=1, max_length=500)
    doi: str | None = Field(default=None, max_length=255)
    authors: list[str] = Field(default_factory=list, max_length=12)
    year: int | None = Field(default=None, ge=1000, le=2100)
    published: str = Field(default="", max_length=10)
    publication_type: PublicationType = "unknown"
    publication_date_conflict: bool = False
    retrieved_at: str | None = Field(default=None, max_length=40)
    abstract_source_index: int = Field(default=0, ge=0, le=11)
    venue: str = Field(default="", max_length=250)
    abstract: str = Field(default="", max_length=4000)
    sources: list[PaperSource] = Field(min_length=1, max_length=12)

    @field_validator("published")
    @classmethod
    def valid_date(cls, value: str) -> str:
        if value and publication_date(value) != value:
            raise ValueError("Expected a valid publication year, year-month or calendar date.")
        return value

    @model_validator(mode="after")
    def consistent_metadata(self) -> Paper:
        if self.publication_date_conflict and (self.year is not None or self.published):
            raise ValueError("Do not report a disputed date as known.")
        if self.year and self.published and int(self.published[:4]) != self.year:
            raise ValueError("Publication date and year disagree.")
        if self.sources and self.abstract_source_index >= len(self.sources):
            raise ValueError("The abstract must refer to a source on this record.")
        if self.retrieved_at is not None:
            instant = datetime.fromisoformat(self.retrieved_at)
            if instant.tzinfo is None or instant > datetime.now(timezone.utc):
                raise ValueError("Expected a past retrieval timestamp with a time zone.")
        return self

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


def publication_date(value: object) -> str:
    """Preserve precision. A provider that reports only a year has no known month or day."""
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}(?:-[0-9]{2}(?:-[0-9]{2})?)?", value):
        return ""
    try:
        day = date.fromisoformat(value + {4: "-01-01", 7: "-01", 10: ""}[len(value)])
    except ValueError:
        return ""
    return value if _year(day.year) else ""


def publication_type(labels: list[object]) -> PublicationType:
    """Use explicit catalogue designations. Journal articles include editorials and letters."""
    tags = {_txt(label, 100).casefold() for label in labels}
    if tags & {"retraction of publication", "retracted publication", "retraction", "withdrawn"}:
        return "withdrawn"
    if tags & {"published erratum", "erratum", "clinical trial protocol", "correction"}:
        return "unknown"
    if "preprint" in tags:
        return "preprint"
    if tags & {"editorial", "comment", "commentary", "perspective"}:
        return "commentary"
    if tags & {"review", "systematic review", "meta-analysis", "meta-analysis of individual participant data"}:
        return "review"
    if tags & {"clinical trial", "randomized controlled trial", "controlled clinical trial", "observational study",
               "clinicaltrial", "randomizedcontrolledtrial", "observationalstudy", "original research",
               "original article", "research-article"}:
        return "original"
    return "unknown"


def _combined_type(first: PublicationType, second: PublicationType) -> PublicationType:
    if "withdrawn" in (first, second):
        return "withdrawn"
    if first == second or second == "unknown":
        return first
    return second if first == "unknown" else "conflicting"


def _make_paper(
    provider: Provider, external_id: str, title: object, doi: str | None, url: str | None,
    authors: list[str], year: object, venue: object = "", abstract: object = "",
    *, published: object = "", labels: list[object] | None = None,
) -> Paper | None:
    name = _txt(title, 500)
    if not (name and external_id and url):
        return None
    known = publication_date(published)
    conflict = bool(known and _year(year) and int(known[:4]) != year)
    return Paper(
        retrieved_at=datetime.now(timezone.utc).isoformat(), publication_date_conflict=conflict,
        title=name, doi=doi, authors=[x for x in authors if x][:12], year=None if conflict else (int(known[:4]) if known else _year(year)),
        published="" if conflict else known, publication_type=publication_type(labels or []),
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
    known = ""
    if 1 <= len(parts) <= 3 and all(type(part) is int and 0 < part <= 2100 for part in parts):
        known = "-".join(f"{part:02d}" for part in parts)
    return _make_paper("crossref", doi or url or "", _first(item.get("title")), doi, url,
                       authors, year, _first(item.get("container-title")), excerpt,
                       published=known, labels=[item.get("type"), item.get("subtype")])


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
                       authors, item.get("publication_year"), venue, published=item.get("publication_date"),
                       labels=[item.get("type"), "retracted publication" if item.get("is_retracted") is True else None])


def _semantic_scholar(item: dict) -> Paper | None:
    ident = _txt(item.get("paperId"), 100)
    if not re.fullmatch(r"[0-9a-fA-F]{40}", ident):
        return None
    doi = normalize_doi(_obj(item.get("externalIds")).get("DOI"))
    url = "https://www.semanticscholar.org/paper/" + ident
    authors = [_txt(_obj(a).get("name"), 150) for a in _arr(item.get("authors"))[:12]]
    return _make_paper("semantic_scholar", ident, item.get("title"), doi, url,
                       authors, item.get("year"), item.get("venue"), item.get("abstract"),
                       published=item.get("publicationDate"), labels=_arr(item.get("publicationTypes")))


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
        # A year and a matching full date can be combined. Never silently
        # prefer one catalogue's calendar or publication type over another.
        left, right = old.published or str(old.year or ""), paper.published or str(paper.year or "")
        conflict = (old.publication_date_conflict or paper.publication_date_conflict
                    or not (left.startswith(right) or right.startswith(left)))
        refs = list(old.sources)
        for ref in paper.sources:
            if len(refs) < 12 and not any((ref.provider, ref.external_id) == (r.provider, r.external_id) for r in refs):
                refs.append(ref)
        # Attribute a quoted abstract to the catalogue that actually supplied it.
        credited = paper.sources[paper.abstract_source_index]
        use_new = len(paper.abstract) > len(old.abstract) and credited in refs
        merged[match] = old.model_copy(update={
            "doi": old.doi or paper.doi, "authors": old.authors or paper.authors,
            "year": None if conflict else old.year or paper.year, "venue": old.venue or paper.venue,
            "published": "" if conflict else max(old.published, paper.published, key=len),
            "publication_date_conflict": conflict,
            "publication_type": _combined_type(old.publication_type, paper.publication_type),
            "abstract": paper.abstract if use_new else old.abstract,
            "abstract_source_index": refs.index(credited) if use_new else old.abstract_source_index,
            "sources": refs,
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


MAX_PAPER_RESPONSE_BYTES = 1024 * 1024
PAPER_ENDPOINTS = frozenset({"https://api.crossref.org/works", "https://api.openalex.org/works",
                             "https://api.semanticscholar.org/graph/v1/paper/search"})


class BoundedPaperClient:
    """Only these reviewed endpoints can be requested through paper discovery.

    Identity encoding avoids an unbounded decompression step before enforcing the
    decoded-body cap. Redirect responses are rejected before reading their body.
    """

    def __init__(self, client: httpx.AsyncClient) -> None:
        self.client = client

    async def get(self, url: str, *, params: dict[str, str | int] | None = None,
                  headers: dict[str, str] | None = None) -> httpx.Response:
        if url not in PAPER_ENDPOINTS:
            raise ValueError("paper_endpoint_forbidden")
        request_headers = {**(headers or {}), "Accept-Encoding": "identity"}
        async with self.client.stream("GET", url, params=params, headers=request_headers,
                                      follow_redirects=False) as response:
            response.raise_for_status()
            if response.headers.get("content-encoding", "identity").lower().strip() not in {"", "identity"}:
                raise ValueError("paper_encoding_forbidden")
            advertised = response.headers.get("content-length")
            if advertised is not None and (not advertised.isdigit() or int(advertised) > MAX_PAPER_RESPONSE_BYTES):
                raise ValueError("paper_response_limit")
            body = bytearray()
            async for chunk in response.aiter_bytes(chunk_size=8192):
                if len(body) + len(chunk) > MAX_PAPER_RESPONSE_BYTES:
                    raise ValueError("paper_response_limit")
                body.extend(chunk)
            return httpx.Response(response.status_code, content=bytes(body), request=response.request,
                                  headers={"Content-Type": "application/json"})


async def _lookup(client: BoundedPaperClient, source: AcademicSource, limit: int) -> tuple[ProviderStatus, list[Paper]]:
    try:
        async with asyncio.timeout(7.0):
            response = await client.get(source.url, params=source.params, headers=source.headers)
        response.raise_for_status()
        rows = source.unpack(_obj(response.json()))
        if not isinstance(rows, list):
            return "unavailable", []
        papers = []
        for row in rows[:limit]:
            try:
                paper = source.parse(_obj(row))
            except ValueError:
                continue
            if paper is not None:
                papers.append(paper)
        return "ok", papers
    except (httpx.HTTPError, TimeoutError, RecursionError, ValueError):
        return "unavailable", []


async def discover(
    client: httpx.AsyncClient | BoundedPaperClient, query: str, limit: int, *,
    openalex: bool = False, openalex_key: str = "", semantic_key: str = "",
    pubmed: bool | None = None, pubmed_email: str = "",
) -> SearchResult:
    statuses: dict[Provider, ProviderStatus] = {
        "crossref": "unavailable", "openalex": "disabled", "semantic_scholar": "disabled",
    }
    sources = [AcademicSource(
        "crossref", "https://api.crossref.org/works",
        {"query.bibliographic": query, "rows": limit, "select": "DOI,title,author,published,URL,container-title,abstract,type"},
        lambda body: _obj(body.get("message")).get("items"), _crossref,
    )]
    if openalex:
        sources.append(AcademicSource(
            "openalex", "https://api.openalex.org/works",
            {"search": query, "per_page": limit, "select": "id,doi,title,publication_year,publication_date,type,is_retracted,authorships,primary_location"},
            lambda body: body.get("results"), _openalex,
            {"Authorization": f"Bearer {openalex_key}"} if openalex_key else None,
        ))
    if semantic_key:
        sources.append(AcademicSource(
            "semantic_scholar", "https://api.semanticscholar.org/graph/v1/paper/search",
            {"query": query, "limit": limit, "fields": "title,year,authors,venue,abstract,externalIds,publicationDate,publicationTypes"},
            lambda body: body.get("data"), _semantic_scholar, {"x-api-key": semantic_key},
        ))
    # The restricted agent tool never opts in. Keep its three-provider contract
    # and endpoint permissions separate from the user-facing Papers and Research APIs.
    bounded = client if isinstance(client, BoundedPaperClient) else BoundedPaperClient(client)
    lookups = {source.name: _lookup(bounded, source, limit) for source in sources}
    if pubmed is not None:
        statuses["pubmed"] = "disabled"
    if pubmed and not isinstance(client, BoundedPaperClient):
        from app.services.pubmed import lookup
        lookups["pubmed"] = lookup(client, query, limit, pubmed_email)
    results = await asyncio.gather(*lookups.values())
    for name, (status, _) in zip(lookups, results):
        statuses[name] = status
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
        if len(paper.published) > 4:
            rows.append(("DA", paper.published.replace("-", "/")))
        if paper.publication_type != "unknown":
            rows.append(("N1", f"Catalogue classification: {paper.publication_type}"))
        if paper.publication_date_conflict:
            rows.append(("N1", "Catalogues report different publication dates."))
        if paper.retrieved_at:
            rows.append(("Y2", paper.retrieved_at[:10].replace("-", "/")))
        if paper.venue:
            rows.append(("T2", paper.venue))
        if paper.doi:
            rows.append(("DO", paper.doi))
        if paper.doi:
            rows.append(("UR", doi_url(paper.doi)))
        elif paper.sources:
            rows.append(("UR", paper.sources[0].url))
        rows.append(("ER", ""))
        entries.append("\r\n".join(f"{tag}  - {_txt(value, 1500)}" for tag, value in rows))
    return "\r\n\r\n".join(entries) + ("\r\n" if entries else "")
