"""Synthetic PubMed E-utility exchanges. All network access uses MockTransport."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from urllib.parse import parse_qs

import httpx
import pytest

from app.services import pubmed

CONTACT = "research@example.org"
TOPIC = "wearable pressure sensors & materials"
BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
EMPTY = {"esearchresult": {"idlist": []}}


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    # Model elapsed time without sleeping or changing asyncio's own clock.
    delays = []

    async def advance(seconds: float) -> None:
        delays.append(seconds)

    monkeypatch.setattr(pubmed, "_next_request", 0.0)
    monkeypatch.setattr(pubmed, "monotonic", lambda: sum(delays))
    monkeypatch.setattr(pubmed, "sleep", advance)
    return delays


def search(handler: Callable, term: str = TOPIC, limit: int = 12, email: str = CONTACT):
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), follow_redirects=True, auth=("fixture", "unused"),
            cookies={"session": "unused"}, params={"default": "unused"}, headers={"x-api-key": "unused"},
        ) as client:
            return await pubmed.lookup(client, term, limit, email)

    return asyncio.run(run())


def test_batched_search_preserves_order_and_minimizes_data(clock):
    requests = []

    def provider(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.headers["Accept-Encoding"] == "identity"
        assert not {"authorization", "x-api-key", "cookie"} & set(request.headers)
        fields = parse_qs(request.content.decode("ascii"))
        common = {"db": ["pubmed"], "retmode": ["json"], "tool": ["medha"], "email": [CONTACT]}
        requests.append(str(request.url))
        if len(requests) == 1:
            assert fields == {**common, "term": [TOPIC], "sort": ["relevance"], "retmax": ["12"]}
            return httpx.Response(200, json={"esearchresult": {"idlist": [
                "34", "001", "0", "-9", "12", "34", "56", "34,53", "99/../", 78, "1234567890", "89", "90"
            ]}})
        assert fields == {**common, "id": ["34,12,56,89"]}
        return httpx.Response(200, json={"result": {
            "uids": ["12", "34", "56", "89", "99"],
            "12": {"uid": "12", "title": "Sensor data", "pubdate": "2020 Jan-Feb",
                   "elocationid": "doi: 10.1234/Other", "pubtype": ["Journal Article"]},
            "34": {"uid": "34", "title": "Elastic <i>films</i> &amp; sensors", "pubdate": "2024 Feb 9",
                   "authors": [{"name": "Park L"}, None], "articleids": [{"idtype": "doi", "value": "10.1234/A"}],
                   "pubtype": ["Systematic Review"], "fulljournalname": "Sensor Journal", "abstract": "Injected",
                   "url": "http://localhost/"},
            "56": {"uid": "42", "title": "Wrong source"},
            "89": {"uid": "89", "title": "Wrong PMID", "articleids": [{"idtype": "pubmed", "value": "90"}]},
            "99": {"uid": "99", "title": "Unrequested source"},
        }})

    status, papers = search(provider)
    assert status == "ok" and [p.sources[0].external_id for p in papers] == ["34", "12"]
    assert requests == [BASE + "esearch.fcgi", BASE + "esummary.fcgi"]
    assert clock == pytest.approx([0.35])
    first, second = papers
    assert first.sources[0].url == "https://pubmed.ncbi.nlm.nih.gov/34/"
    assert first.title == "Elastic films & sensors" and first.authors == ["Park L"]
    assert first.venue == "Sensor Journal" and first.abstract == ""
    assert first.doi == "10.1234/a" and first.published == "2024-02-09"
    assert first.publication_type == "review"
    assert second.doi == "10.1234/other" and second.published == "2020"
    assert second.publication_type == "unknown"


def test_retractions_reach_catalogue_and_sort_date_never_invents_precision():
    def provider(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("esearch.fcgi"):
            return httpx.Response(200, json={"esearchresult": {"idlist": ["1", "2", "3"]}})
        return httpx.Response(200, json={"result": {
            "1": {"uid": "1", "title": "Withdrawn", "pubtype": ["Review", "Retracted Publication"],
                  "pubdate": "2024 May", "sortpubdate": "2024/05/01 00:00"},
            "2": {"uid": "2", "title": "Bad date", "pubdate": "2023 Feb 29", "epubdate": "2023 Feb 27"},
            "3": {"uid": "3", "title": "Unknown", "sortpubdate": "2024/01/01 00:00"},
        }})

    status, papers = search(provider)
    assert status == "ok" and papers[0].publication_type == "withdrawn"
    assert [p.published for p in papers] == ["2024-05", "2023-02-27", ""]


def test_bad_contact_or_query_never_reaches_provider():
    def forbidden(request: httpx.Request) -> httpx.Response:
        pytest.fail("Invalid request left Medha")

    for kwargs in ({"email": ""}, {"email": "bad..name@example.org"}, {"email": "name@bad..example"},
                   {"email": CONTACT + "\r\nx: y"}, {"term": "  "}, {"term": "X" * 301},
                   {"limit": 0}, {"limit": 21}):
        assert search(forbidden, **kwargs) == ("unavailable", [])


def test_empty_results_need_no_summary_request():
    def provider(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == BASE + "esearch.fcgi"
        return httpx.Response(200, json=EMPTY)

    assert search(provider) == ("ok", [])


@pytest.mark.parametrize("body", [
    {}, {"error": "busy"}, {"esearchresult": {"idlist": [], "ERROR": "malformed"}},
    {"esearchresult": {"idlist": ["99&term=extra", None, 7]}}, {"esearchresult": {"idlist": "123"}},
])
def test_errors_do_not_turn_into_empty_search_success(body):
    def provider(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == BASE + "esearch.fcgi"
        return httpx.Response(200, json=body)
    assert search(provider) == ("unavailable", [])


@pytest.mark.parametrize("failure", ["redirect", "compressed", "advertised", "oversize", "html", "timeout", "throttle"])
def test_both_requests_require_bounded_json_from_the_expected_host(failure):
    class Payload(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            if failure != "oversize":
                pytest.fail("Read content before validating headers")
            yield b" " * (512 * 1024 + 16384)
            pytest.fail("Read beyond the response budget")

    def provider(request: httpx.Request) -> httpx.Response:
        if str(request.url) == BASE + "esearch.fcgi":
            return httpx.Response(200, json={"esearchresult": {"idlist": ["1"]}})
        assert str(request.url) == BASE + "esummary.fcgi"
        if failure == "redirect":
            return httpx.Response(307, headers={"location": "http://localhost/unsafe"})
        if failure == "timeout":
            raise httpx.ReadTimeout("synthetic provider error")
        if failure == "throttle":
            return httpx.Response(429)
        headers = {"content-type": "text/html" if failure == "html" else "application/json"}
        if failure == "advertised":
            headers["content-length"] = str(512 * 1024 + 1)
        if failure == "compressed":
            headers["content-encoding"] = "gzip"
        return httpx.Response(200, headers=headers, stream=Payload())

    assert search(provider) == ("unavailable", [])


def test_concurrent_calls_are_shed_and_cancelled_requests_still_consume_quota(clock):
    async def run():
        started = asyncio.Event()

        async def provider(request: httpx.Request) -> httpx.Response:
            if not started.is_set():
                started.set()
                await asyncio.Event().wait()
            return httpx.Response(200, json=EMPTY)

        async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as client:
            first = asyncio.create_task(pubmed.lookup(client, TOPIC, 1, CONTACT))
            await asyncio.wait_for(started.wait(), 1)
            assert await pubmed.lookup(client, TOPIC, 1, CONTACT) == ("unavailable", [])
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            assert await pubmed.lookup(client, TOPIC, 1, CONTACT) == ("ok", [])
            assert clock == pytest.approx([0.35])

    asyncio.run(run())


def test_wall_deadline_includes_both_provider_calls(monkeypatch):
    async def stalled(request: httpx.Request) -> httpx.Response:
        if str(request.url) == BASE + "esearch.fcgi":
            return httpx.Response(200, json={"esearchresult": {"idlist": ["1"]}})
        await asyncio.sleep(0.1)
        return httpx.Response(200, json={"result": {"1": {"uid": "1", "title": "Too late"}}})

    monkeypatch.setattr(pubmed, "_TIMEOUT", 0.02)
    assert search(stalled) == ("unavailable", [])
