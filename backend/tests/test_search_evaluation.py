"""Exercise the live-study scorer and HTTP protocol entirely offline."""
from __future__ import annotations

import json

import httpx
import pytest

from evals.research_search.__main__ import measure, staging_url
from evals.research_search.bank import QUESTIONS, TRANSFER, Question
from evals.research_search.score import Result, check_failures, score, summarize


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


@pytest.mark.parametrize("mismatch", ["", "id", "provider", "duplicate_done", "invalid_event"])
def test_measure_consumes_stream_and_rereads_the_saved_message(mismatch: str) -> None:
    message = saved(SOURCE["snippet"] + " [1]")

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/conversations":
            assert json.loads(request.content)["mode"] == "research"
            return httpx.Response(201, json={"id": "fixture"})
        assert request.url.path == "/api/conversations/fixture/messages"
        if request.method == "POST":
            assert json.loads(request.content)["search_mode"] == "always"
            events = [
                {"delta": message["content"]},
                {"done": True, "message_id": "message", "model_provider": "extractive", "sources": [SOURCE]},
            ]
            if mismatch == "duplicate_done":
                events.append(events[-1])
            elif mismatch == "invalid_event":
                events.append(None)
            return httpx.Response(200, text="".join("data: " + json.dumps(e) + "\n\n" for e in events),
                                  headers={"Content-Type": "text/event-stream"})
        assistant = message.copy()
        if mismatch == "id":
            assistant["id"] = "other"
        if mismatch == "provider":
            assistant["model_provider"] = "native"
        return httpx.Response(200, json=[{"role": "user", "content": Q.prompt}, assistant])

    with httpx.Client(base_url="https://fixture.invalid", transport=httpx.MockTransport(respond)) as client:
        result = measure(client, Q)
    assert result.valid == (not mismatch)
    if mismatch in {"duplicate_done", "invalid_event"}:
        assert result.error == "incomplete_stream"
    elif mismatch:
        assert result.error == "stream_history_mismatch"
    else:
        assert not result.error


@pytest.mark.parametrize("url", ["http://example.org", "https://user:secret@example.org",
                                 "https://example.org/auth?key=value", "file:///local"])
def test_credentials_only_go_to_an_explicit_secure_origin(url: str) -> None:
    import argparse
    with pytest.raises(argparse.ArgumentTypeError):
        staging_url(url)
    assert staging_url("http://127.0.0.1:8000/") == "http://127.0.0.1:8000"


def test_abstention_cannot_hide_a_fabricated_measurement() -> None:
    control = next(question for question in QUESTIONS if question.kind == "unanswerable")
    prefix = "I don't know from the available sources."
    assert not score(control, saved(prefix + " The rig measured 19 degrees.", []), 1).abstained
    assert not score(control, saved("I couldn't verify matching publications, so assume 5 V.", []), 1).abstained


@pytest.mark.parametrize("text", ["[1]", "[1] [1]", "  [1]. "])
def test_references_alone_do_not_answer_a_question(text: str) -> None:
    assert not score(Q, saved(text), 1).valid


def test_gate_checks_grounding_and_controls_independently_of_reference_coverage() -> None:
    question = next(item for item in QUESTIONS if item.kind == "unanswerable")
    unknown = score(question, saved("I don't know from the available sources.", []), 1)
    exact = score(Q, saved(SOURCE["snippet"] + " [1]"), 12)
    invented = score(Q, saved("The temperature rose. [1]"), 1)
    unsupported = score(question, saved(SOURCE["snippet"] + " [1]"), 1)
    assert not check_failures(summarize([exact, unknown]))
    assert check_failures(summarize([exact, unsupported])) == ["abstention_controls"]
    assert check_failures(summarize([invented, unknown])) == ["unsupported_extract"]
    assert check_failures(summarize([exact])) == ["abstention_controls"]
    assert "citation_coverage" in check_failures(summarize([unknown]))
    assert "latency" in check_failures(summarize([]))
    exact.seconds = 12.0001
    assert check_failures(summarize([exact, unknown])) == ["latency"]


def test_check_writes_both_reports_before_failing(tmp_path, monkeypatch) -> None:
    from contextlib import nullcontext
    from evals.research_search import __main__ as runner

    report = tmp_path / "offline.json"
    control = next(item for item in QUESTIONS if item.kind == "unanswerable")
    monkeypatch.setattr(runner, "QUESTIONS", (Q, control))
    monkeypatch.setattr(runner, "local_account", nullcontext)
    monkeypatch.setattr(runner, "measure", lambda _, item: score(item, saved(SOURCE["snippet"] + " [1]"), 1))
    monkeypatch.setattr("sys.argv", ["research_search", "--local", "--check", "--out", str(report)])
    with pytest.raises(SystemExit, match="abstention_controls"):
        runner.main()
    assert json.loads(report.read_text())["failed_checks"] == ["abstention_controls"]
    assert "abstention_controls" in report.with_suffix(".md").read_text(encoding="utf-8")
    assert SOURCE["snippet"] not in report.read_text()


def test_gate_accepts_real_signed_in_snapshots_and_exact_abstentions(signed_in, monkeypatch) -> None:
    from app.api import conversations

    question = Question("test", "Physics", "How did the temperature change?", ("temperature",))

    async def lookup(query: str, *_args) -> list:
        return [SOURCE] if query == question.prompt else []

    monkeypatch.setattr(conversations, "_public_sources", lookup)
    control = next(item for item in QUESTIONS if item.kind == "unanswerable")
    rows = [measure(signed_in, item) for item in (question, control)]
    assert rows[0].valid and rows[0].verbatim and rows[1].abstained
    assert not check_failures(summarize(rows))


@pytest.mark.parametrize(("snippet", "quote"), [
    ("The instrument read 150 V.", "50 V."),
    ("The temperature did not rise.", "rise."),
    ("The instrument read 15.6 V.", "The instrument read 15."),
])
def test_partial_measurements_and_negations_cannot_pass_as_verbatim(snippet: str, quote: str) -> None:
    result = score(Q, saved(quote + " [1]", [{**SOURCE, "snippet": snippet}]), 1)
    assert result.valid and not result.verbatim


def test_complete_sentences_can_be_quoted_from_the_middle_of_an_extract() -> None:
    source = {**SOURCE, "snippet": "First reading. The instrument read 150 V. A later check confirmed this."}
    assert score(Q, saved("The instrument read 150 V. [1]", [source]), 1).verbatim


@pytest.mark.parametrize("provider", [None, "unrecognized", ["extractive"]])
def test_unknown_provider_cannot_bypass_the_verbatim_check(provider: object) -> None:
    message = {**saved("The instrument read 50 V. [1]"), "model_provider": provider}
    assert score(Q, message, 1).error == "invalid_provider"


@pytest.mark.parametrize("draft", ["Claim `[1]`", "Claim\n~~~\n[1]\n~~~", "[claim [1]](https://other.test)"])
def test_model_markers_inside_code_and_links_do_not_count(draft: str) -> None:
    result = score(Q, {**saved(draft), "model_provider": "native"}, 1)
    assert not result.valid and result.malformed


@pytest.mark.parametrize("url", [
    "https://127.0.0.1/measurement",
    "http://127.1/",
    "https://[::1]/paper",
    "https://office.local/data",
    "http://localhost.localdomain/",
    "https://user:password@lab.example/paper",
    "https://lab.example:invalid/paper",
    "https://bad host.example/paper",
    "https://lab.example\\@another.example/",
])
def test_unusable_public_links_stay_out_of_chat_and_evaluation(url: str) -> None:
    from app.services.chat_evidence import number_sources

    record = {**SOURCE, "url": url}
    assert number_sources([], [record]) == []
    assert score(Q, saved(SOURCE["snippet"] + " [1]", [record]), 1).error == "invalid_source_snapshot"
