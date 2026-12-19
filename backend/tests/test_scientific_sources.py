"""User-facing scientific discovery and citation contracts. No live providers."""
from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import datetime, timezone

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.api import conversations, papers
from app.db import SessionLocal
from app.models import SavedPaper
from app.services import pubmed, research
from app.services.chat_evidence import number_sources, pubmed_topic
from app.services.papers import (
    BoundedPaperClient, Paper, _crossref, _openalex, _semantic_scholar, discover, merge_papers,
    publication_date, publication_type,
)

from .test_chat_safety import completed
from .test_intelligence_api import ROOT, preview, project, submit
from .test_intelligence_api import gateway as gateway
from .test_intelligence_api import offline as offline
from .test_papers import paper_payload


URL = "https://pubmed.ncbi.nlm.nih.gov/12345678/"
TOPIC = "wearable pressure sensors"
QUERY = "Find PubMed papers on " + TOPIC
TITLE = "Wearable pressure sensors for gait measurement"


def _record() -> Paper:
    result = pubmed._paper("12345678", {
        "uid": "12345678", "title": TITLE, "pubdate": "2024 Feb", "pubtype": ["Review"],
        "authors": [{"name": "Kai Test"}], "fulljournalname": "Test Journal",
    })
    assert result
    return result


def _chat(client: TestClient) -> str:
    conversation = client.post("/api/conversations", json={"mode": "research"}).json()
    return f"/api/conversations/{conversation['id']}/messages"


@pytest.fixture
def catalogue(monkeypatch):
    calls = []
    settings = replace(papers.settings, pubmed_enabled=True, pubmed_email="operator@example.org")
    for module in (papers, research):
        monkeypatch.setattr(module, "settings", settings)

    async def lookup(client, topic, limit, email):
        assert not client.follow_redirects and not client.trust_env
        assert email == "operator@example.org"
        calls.append((topic, limit))
        return "ok", [_record()]

    monkeypatch.setattr(pubmed, "lookup", lookup)
    return calls


def test_contact_required_before_enabling_catalogue():
    with pytest.raises(ValueError, match="MEDHA_PUBMED_EMAIL"):
        replace(papers.settings, pubmed_enabled=True, pubmed_email="not-a-contact")


def test_paper_search_requires_explicit_opt_in_on_each_query(signed_in, monkeypatch, catalogue):
    async def ordinary(*args):
        return "ok", []

    monkeypatch.setattr("app.services.papers._lookup", ordinary)
    path = "/api/papers/search"
    for include in ("true", 1, "yes"):
        assert signed_in.post(path, json={"query": TOPIC, "pubmed": include}).status_code == 422
    original = papers.settings
    monkeypatch.setattr(papers, "settings", replace(original, pubmed_enabled=False))
    disabled = signed_in.post(path, json={"query": TOPIC, "pubmed": True}).json()
    assert disabled["providers"]["pubmed"] == "disabled" and not catalogue
    monkeypatch.setattr(papers, "settings", original)
    result = signed_in.post(path, json={"query": TOPIC, "pubmed": True}).json()
    assert result["providers"]["pubmed"] == "ok"
    paper, = result["papers"]
    assert paper["publication_type"] == "review" and paper["published"] == "2024-02"
    assert datetime.fromisoformat(paper["retrieved_at"]) <= datetime.now(timezone.utc)
    assert signed_in.post(path, json={"query": TOPIC}).json()["papers"] == []
    assert catalogue == [(TOPIC, 12)]
    saved = "/api/projects/" + project(signed_in) + "/papers"
    signed_in.post(saved, json=paper).raise_for_status()
    assert signed_in.get(saved).json()[0]["paper"] == paper
    ris = signed_in.get(saved + "/export").text
    assert "DA  - 2024/02" in ris and "Catalogue classification: review" in ris
    assert "2024/02/01" not in ris and URL in ris and "Y2  - " in ris


def test_no_private_content_leaves_any_catalogue_entry_point(signed_in, monkeypatch, catalogue):
    def forbidden(*args, **kwargs):
        pytest.fail("private topic reached a provider or retrieval")

    monkeypatch.setattr(papers, "discover", forbidden)
    monkeypatch.setattr(conversations, "retrieve_context", forbidden)
    path = _chat(signed_in)
    for topic in ("my unpublished trial ABC-431", "our lab measurements", "remember my password"):
        prompt = "Find PubMed papers on " + topic
        for url, body in (
            ("/api/papers/search", {"query": topic, "pubmed": True}),
            (path, {"content": prompt, "search_mode": "always"}),
            (ROOT, {"prompt": prompt, "search_mode": "always"}),
        ):
            response = signed_in.post(url, json=body)
            assert response.status_code == 422 and topic not in response.text
    assert signed_in.get(path).json() == [] and not catalogue


def test_only_requested_public_topic_is_disclosed_and_title_citation_survives_replay(
    signed_in, monkeypatch, catalogue,
):
    def forbidden(*args, **kwargs):
        pytest.fail("a named lookup attempted private retrieval")

    monkeypatch.setattr(conversations, "retrieve_context", forbidden)
    monkeypatch.setattr(conversations, "settings", replace(conversations.settings,
                        research_synthesis=True, memory_semantic_enabled=True, embedding_model="fixture"))
    path = _chat(signed_in)
    for action in ("send", "resend", "regenerate"):
        if action == "send":
            response = signed_in.post(path, json={"content": QUERY, "search_mode": "auto"})
        else:
            rows = signed_in.get(path).json()
            row = rows[0] if action == "resend" else rows[-1]
            response = signed_in.post(f"{path}/{row['id']}/{action}", json={"search_mode": "always"})
        answer, end = completed(response)
        assert answer == TITLE + " [1]" and end["model_provider"] == "extractive"
        saved = signed_in.get(path).json()[-1]
        assert saved["sources"] == end["sources"] and saved["content"] == answer
        ref, = saved["sources"]
        assert ref["url"] == URL and ref["provider"] == "pubmed"
        assert ref["published"] == "2024-02" and ref["publication_type"] == "review"
        assert not ref["snippet"] and ref["retrieved_at"]
    assert catalogue == [(TOPIC, 6)] * 3


def test_named_search_never_falls_back_when_disabled_or_unavailable(signed_in, monkeypatch, catalogue):
    path = _chat(signed_in)
    for options in ({}, {"search_mode": "off"}, {"search_mode": "always", "web_search": False}):
        answer, end = completed(signed_in.post(path, json={"content": QUERY, **options}))
        assert "off" in answer and end["sources"] == []
    monkeypatch.setattr(research, "settings", replace(research.settings, pubmed_enabled=False))
    body = {"content": QUERY, "search_mode": "always"}
    assert "disabled" in completed(signed_in.post(path, json=body))[0]

    async def timeout(*args):
        raise TimeoutError

    monkeypatch.setattr(conversations, "search_pubmed", timeout)
    answer, end = completed(signed_in.post(path, json=body))
    assert "unavailable" in answer and not end["sources"] and not catalogue
    assert pubmed_topic('Find papers titled "PubMed papers on batteries"') is None


def test_intelligence_catalogue_only_after_confirmation(signed_in, gateway, monkeypatch, catalogue):
    monkeypatch.setenv("MEDHA_INTELLIGENCE_CLASSIFIER", "controlled")
    prompt = "List PubMed papers on how to build a simulation of wearable pressure sensors"
    plan = preview(signed_in, prompt, search_mode="auto", project_id=project(signed_in))
    assert plan["workflow"] == "research" and plan["provider"] == "extractive"
    assert not catalogue and not gateway.requests
    result = submit(signed_in, plan, prompt)
    assert result["verification"]["source_numbers"] == [1] and TITLE in result["answer"]
    assert not result["run_id"] and not gateway.requests and not result["usage"]["gateway_calls"]
    assert catalogue == [("how to build a simulation of wearable pressure sensors", 6)]


@pytest.mark.parametrize("url", [
    "https://localhost/", "https://127.1/", "https://[::1]/", "https://0x7f000001/",
    "https://user@publisher.example/", "https://10.0.0.8/", "https://publisher.example:99999/",
])
def test_nonpublic_or_malformed_links_cannot_be_sources(url):
    assert not _crossref({"title": ["Invalid source"], "URL": url})
    assert number_sources([], [{"url": url, "title": "Injected link"}]) == []


def test_catalogue_dates_types_and_abstract_provenance_survive_doi_merge():
    first = _crossref({"title": [TITLE], "DOI": "10.1234/sensor", "type": "journal-article",
                       "published": {"date-parts": [[2024]]}})
    second = _semantic_scholar({
        "paperId": "f" * 40, "title": TITLE, "externalIds": {"DOI": "10.1234/SENSOR"},
        "publicationDate": "2024-02-29", "publicationTypes": ["Review", "JournalArticle"],
        "abstract": "This is the recorded excerpt.",
    })
    merged, = merge_papers([first, second], 6)
    assert merged.published == "2024-02-29" and merged.publication_type == "review"
    source, = research._academic_sources([merged])
    assert source["url"] == second.sources[0].url and source["snippet"] == second.abstract
    other = _openalex({"id": "https://openalex.org/W88", "title": TITLE, "doi": "10.1234/sensor",
                       "publication_date": "2023-01-01", "type": "editorial"})
    disputed, = merge_papers([merged, other, first], 6)
    assert disputed.publication_date_conflict and disputed.year is None and not disputed.published
    assert disputed.publication_type == "conflicting" and not research._academic_sources([disputed])
    withdrawn = second.model_copy(update={"publication_type": "withdrawn"})
    retracted, = merge_papers([withdrawn, first, second], 6)
    assert retracted.publication_type == "withdrawn" and not research._academic_sources([retracted])
    notice = _openalex({"id": "https://openalex.org/W89", "title": TITLE, "is_retracted": True})
    assert notice.publication_type == "withdrawn" and not research._academic_sources([notice])
    assert publication_type(["JournalArticle"]) == "unknown"
    assert publication_type(["Randomized Controlled Trial"]) == "original"
    assert publication_type(["comment"]) == "commentary"
    assert publication_type(["preprint"]) == "preprint"
    assert publication_type(["Systematic Review"]) == "review"
    for value in ("2025-02-29", "2024-13", "unknown", "02/2024", "2024-06-31", 2024):
        assert publication_date(value) == ""


def test_save_validates_links_and_dates_while_preserving_older_collections(signed_in):
    path = "/api/projects/" + project(signed_in) + "/papers"
    data = _record().model_dump()
    for update in ({"published": "2024-02-31"}, {"year": 1999}, {"abstract_source_index": 1},
                   {"retrieved_at": "2100-12-21T00:00:00Z"}, {"retrieved_at": "2023-01-01"}):
        assert signed_in.post(path, json={**data, **update}).status_code == 422
    for url in ("https://other.example/12345678/", URL.replace("12345678", "12")):
        bad = {**data, "sources": [{**data["sources"][0], "url": url}]}
        assert signed_in.post(path, json=bad).status_code == 422
    signed_in.post(path, json=paper_payload()).raise_for_status()
    with SessionLocal.begin() as db:
        row = db.scalars(select(SavedPaper)).one()
        row.paper = {**row.paper, "published": "n/a"}
    assert signed_in.get(path).json()[0]["paper"]["published"] == ""
    assert "PY  - 2024" in signed_in.get(path + "/export").text
    with SessionLocal.begin() as db:
        row = db.scalars(select(SavedPaper)).one()
        row.paper = {**row.paper, "doi": None, "abstract": "No link to verify this",
                     "sources": [{**row.paper["sources"][0], "url": "https://127.0.0.1/internal"}]}
    legacy, = signed_in.get(path).json()
    assert legacy["paper"]["sources"] == [] and not legacy["paper"]["abstract"]
    assert "127.0.0.1" not in signed_in.get(path + "/export").text
    assert signed_in.post(path, json=legacy["paper"]).status_code == 422
    assert signed_in.delete(path + "/" + legacy["id"]).status_code == 204


def test_restricted_agent_cannot_inherit_the_pubmed_endpoint(catalogue):
    def handler(request):
        assert request.url.host == "api.crossref.org"
        return httpx.Response(200, json={"message": {"items": []}})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await discover(BoundedPaperClient(client), TOPIC, 2, pubmed=True,
                                  pubmed_email="operator@example.org")

    assert asyncio.run(run()).providers["pubmed"] == "disabled" and not catalogue
