from __future__ import annotations

import asyncio

import httpx
from fastapi.testclient import TestClient
from . import signup_details

from app.api import papers as endpoints
from app.services.papers import Paper, SearchResult, discover, merge_papers, normalize_doi


def paper_payload(doi="https://doi.org/10.1234/BATTERY"):
    return {
        "title": "Research battery reference", "doi": doi,
        "authors": ["Kai Test"], "year": 2024, "venue": "Sample journal",
        "sources": [{"provider": "crossref", "external_id": "sample", "url": "https://doi.org/10.1234/battery"}],
    }


def test_unified_discovery_deduplicates_and_surfaces_partial_failure():
    def provider(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host == "api.crossref.org":
            assert request.url.params["query.bibliographic"] == "synthetic fixture"
            return httpx.Response(200, json={"message": {"items": [
                {"DOI": "10.1234/BATTERY", "title": ["Research Battery Reference"], "author": ["bad item"]},
                {"DOI": "10.1234/OTHER", "title": ["A separate paper"]},
            ]}})
        if host == "api.openalex.org":
            assert request.headers["Authorization"] == "Bearer test-key"
            return httpx.Response(200, json={"results": [{
                "id": "https://openalex.org/W123", "doi": "https://doi.org/10.1234/battery",
                "title": "Research Battery Reference", "publication_year": 2024,
                "authorships": [{"author": {"display_name": "Kai Test"}}],
            }]})
        assert host == "api.semanticscholar.org"
        return httpx.Response(429)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as client:
            return await discover(client, "synthetic fixture", 10, openalex=True,
                                  openalex_key="test-key", semantic_key="test-s2-key")

    result = asyncio.run(run())
    assert result.providers == {"crossref": "ok", "openalex": "ok", "semantic_scholar": "unavailable"}
    assert len(result.papers) == 2
    first = result.papers[0]
    assert first.doi == "10.1234/battery"
    assert first.authors == ["Kai Test"]
    assert {source.provider for source in first.sources} == {"crossref", "openalex"}


def test_semantic_scholar_metadata_and_distinct_dois():
    def provider(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.crossref.org":
            return httpx.Response(200, json={"message": {"items": []}})
        assert request.headers["x-api-key"] == "fixture-key"
        return httpx.Response(200, json={"data": [
            {"paperId": "a" * 40, "title": "Different versions", "year": 2024,
             "authors": [{"name": "Kai Test"}], "externalIds": {"DOI": "10.1234/preprint"}},
            {"paperId": "b" * 40, "title": "Different versions", "year": 2024,
             "authors": [{"name": "Kai Test"}], "externalIds": {"DOI": "10.1234/journal"}},
            {"paperId": "x", "title": "Malformed identifier"},
        ]})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as client:
            return await discover(client, "versions", 10, semantic_key="fixture-key")

    result = asyncio.run(run())
    assert result.providers["openalex"] == "disabled"
    assert result.providers["semantic_scholar"] == "ok"
    assert {paper.doi for paper in result.papers} == {"10.1234/preprint", "10.1234/journal"}
    assert normalize_doi("https://doi.org/10.1234/A%20B") is None
    assert len(merge_papers(result.papers, 10)) == 2


def test_search_requires_session_and_surfaces_normalized_results(client: TestClient, monkeypatch):
    async def fake(_client, query, limit, **kwargs):
        assert query == "battery electrolyte"
        assert limit == 12
        return SearchResult(papers=[Paper.model_validate(paper_payload())], providers={"crossref": "ok"})

    monkeypatch.setattr(endpoints, "discover", fake)
    assert client.post("/api/papers/search", json={"query": "battery electrolyte"}).status_code == 401
    assert client.post("/api/auth/register", json=signup_details("paper@example.org", "long-local-password")).status_code == 201
    assert client.post("/api/papers/search", json={"query": " "}).status_code == 422
    response = client.post("/api/papers/search", json={"query": " battery electrolyte "})
    assert response.status_code == 200
    assert response.json()["papers"][0]["doi"] == "10.1234/battery"


def test_collection_save_export_and_user_isolation(signed_in: TestClient):
    client = signed_in
    project = client.post("/api/projects", json={"name": "Electrolytes"}).json()
    path = f"/api/projects/{project['id']}/papers"
    first = client.post(path, json=paper_payload())
    assert first.status_code == 200
    item_id = first.json()["id"]
    assert client.post(path, json=paper_payload("10.1234/battery")).json()["id"] == item_id
    unsafe = paper_payload()
    unsafe["sources"][0]["url"] = "javascript:alert(1)"
    assert client.post(path, json=unsafe).status_code == 422
    assert len(client.get(path).json()) == 1
    ris = client.get(path + "/export")
    assert "DO  - 10.1234/battery" in ris.text
    assert ris.headers["cache-control"] == "no-store"
    with TestClient(client.app) as other:
        assert other.post("/api/auth/register", json=signup_details("other@example.org", "other-long-password")).status_code == 201
        assert other.get(path).status_code == 404
        assert other.get(path + "/export").status_code == 404
        assert other.post(path, json=paper_payload()).status_code == 404
        assert other.delete(f"{path}/{item_id}").status_code == 404
    assert client.delete(f"{path}/{item_id}").status_code == 204
    assert client.get(path).json() == []
