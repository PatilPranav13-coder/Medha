"""Exercise the live-study scorer and HTTP protocol entirely offline."""
from __future__ import annotations

import json

import httpx
import pytest

from evals.research_search.__main__ import measure, staging_url
from evals.research_search.bank import QUESTIONS, TRANSFER, Question
from evals.research_search.score import Result, score, summarize


Q = Question("thermal", "Physics", "What changed in the fixture?", ("temperature",))
SOURCE = {"n": 1, "title": "Cooling experiment", "snippet": "The temperature fell by five degrees.",
          "kind": "web", "url": "https://lab.example/cooling"}


def saved(text: str, sources: list[dict] | None = None) -> dict:
    return {"id": "message", "role": "assistant", "content": text, "model_provider": "extractive",
            "sources": [SOURCE] if sources is None else sources}


def test_bank_and_independent_quality_measures() -> None:
    assert len({q.id for q in QUESTIONS}) == len({q.prompt for q in QUESTIONS}) == len(QUESTIONS) == 36
    assert len(TRANSFER) == 14
    assert not {q.prompt for q in QUESTIONS}.intersection(q.prompt for q in TRANSFER)
    for q in (*QUESTIONS, *TRANSFER):
        assert bool(q.concepts) == (q.kind != "unanswerable")
    exact = score(Q, saved(SOURCE["snippet"] + " [1]"), 0.83)
    unrelated = score(Q, saved("The current rose. [1]"), 0.9)
    assert exact.valid and exact.verbatim and exact.concepts
    assert unrelated.valid and not unrelated.verbatim and not unrelated.concepts
    absent = score(Q, saved("The temperature rose. [2]"), 0.4)
    assert absent.nonexistent == 1 and not absent.valid
    assert not score(Q, saved("No citation"), 1).valid
    assert not score(Q, saved("A number [1]", [SOURCE, SOURCE]), 1).valid
    assert not score(Q, saved("The temperature fell. [1]", [{**SOURCE, "url": "/api/projects/private"}]), 1).valid
    assert not score(Q, saved("The temperature fell. [1]", [{**SOURCE, "url": "https://127.0.0.1/"}]), 1).valid
    controls = [q for q in QUESTIONS if q.kind == "unanswerable"]
    abstain = score(controls[0], saved("I don't know from the available sources.", []), 0.3)
    report = summarize([exact, unrelated, absent, abstain, Result(Q.id, Q.domain, Q.kind, error="http_503")])
    assert report["valid_answers"] == 2 and report["answerable"] == 4
    assert report["correct_abstentions"] == 1 and report["errors"] == 1 and report["verbatim_extracts"] == 1
    assert report["p95_seconds"] == 0.9 and report["timed_requests"] == 4


@pytest.mark.parametrize("marker", ["[S1]", "[1-2]", "[01]", "[1](https://other.example)", "[0]"])
def test_invalid_reference_format(marker: str) -> None:
    result = score(Q, saved("The temperature fell. " + marker), 1)
    assert result.malformed and not result.valid


def test_publication_requires_relevant_catalogue_titles() -> None:
    q = Question("papers", "Research", "Find papers on solar cells.", ("solar",), "publication")
    paper = {**SOURCE, "title": "Solar cells", "kind": "academic", "snippet": ""}
    item = score(q, saved("Solar cells [1]", [paper]), 1)
    assert item.valid and item.verbatim and item.concepts
    assert not score(q, saved("Solar cells [1]", [{**paper, "kind": "web"}]), 1).concepts
    other = {**paper, "n": 2, "title": "Other work"}
    assert not score(q, saved("Solar cells [1]\n\nOther work [2]", [paper, other]), 1).concepts


@pytest.mark.parametrize("mismatch", [True, False])
def test_measure_consumes_stream_and_rereads_the_saved_message(mismatch: bool) -> None:
    message = saved(SOURCE["snippet"] + " [1]")

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/conversations":
            assert json.loads(request.content)["mode"] == "research"
            return httpx.Response(201, json={"id": "fixture"})
        assert request.url.path == "/api/conversations/fixture/messages"
        if request.method == "POST":
            assert json.loads(request.content)["search_mode"] == "always"
            events = [{"delta": message["content"]}, {"done": True, "message_id": "message", "sources": [SOURCE]}]
            return httpx.Response(200, text="".join("data: " + json.dumps(e) + "\n\n" for e in events),
                                  headers={"Content-Type": "text/event-stream"})
        assistant = {**message, "id": "other"} if mismatch else message
        return httpx.Response(200, json=[{"role": "user", "content": Q.prompt}, assistant])

    with httpx.Client(base_url="https://fixture.invalid", transport=httpx.MockTransport(respond)) as client:
        result = measure(client, Q)
    assert result.valid is not mismatch
    assert (result.error == "stream_history_mismatch") is mismatch


@pytest.mark.parametrize("url", ["http://example.org", "https://user:secret@example.org",
                                 "https://example.org/auth?key=value", "file:///local"])
def test_credentials_only_go_to_an_explicit_secure_origin(url: str) -> None:
    import argparse
    with pytest.raises(argparse.ArgumentTypeError):
        staging_url(url)
    assert staging_url("http://127.0.0.1:8000/") == "http://127.0.0.1:8000"
