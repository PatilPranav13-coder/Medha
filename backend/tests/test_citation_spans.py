"""A valid source number alone cannot substantiate a scientific claim."""
import hashlib
import json
from dataclasses import replace

import pytest

from app.api import conversations
from app.services.chat_evidence import ABSTENTION, cited_sources, matching_evidence, number_sources
from app.services.citation_spans import bind_spans

from .test_grounded_chat import research


def _study(monkeypatch, rows: list[dict], draft: str) -> None:
    async def sources(*_args):
        return [dict(row) for row in rows]

    async def generate(messages, model_name, on_usage=None):
        for index in range(0, len(draft), 7):
            yield draft[index:index + 7]

    monkeypatch.setattr(conversations, "_public_sources", sources)
    monkeypatch.setattr(conversations, "stream_chat", generate)
    monkeypatch.setattr(conversations, "settings", replace(conversations.settings, research_synthesis=True))


def _source(snippet: str, name: str = "power") -> dict:
    return {"title": f"Test results for {name}", "url": f"https://example.org/{name}",
            "kind": "web", "snippet": snippet}


def _ask(client, path: str, query: str) -> dict:
    response = client.post(path, json={"content": query, "search_mode": "always"}).raise_for_status()
    events = [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")]
    saved = client.get(path).raise_for_status().json()[-1]
    assert events[-1]["done"] is True
    assert "".join(event.get("delta", "") for event in events) == saved["content"]
    assert events[-1]["sources"] == saved["sources"]
    return saved


FACT = "The battery delivered 48 joules under load."


@pytest.mark.parametrize("subject,quantity,value,unit", [
    ("heater", "power", "35", "W"), ("ammeter", "current", "0.53", "A"),
    ("coil", "resistance", "120", "ohms"), ("sample", "mass", "2.34", "kg"),
    ("vessel", "pressure", "101.2", "kPa"), ("probe", "temperature", "284", "K"),
    ("circuit", "voltage", "2.5", "V"), ("flywheel", "energy", "112", "J"),
    ("balance", "force", "14.6", "N"),
])
def test_instrument_citation_decisions(subject: str, quantity: str, value: str, unit: str) -> None:
    """Compare the number-only rule with the strict research rule on the same 11 drafts."""
    question = f"What {subject} {quantity} was measured?"
    fact = f"The {subject} recorded {value} {unit}."
    docs = [
        {"n": 1, "title": "Calibration", "kind": "web", "url": "https://example.org/a",
         "snippet": "Calibration was performed in December. " + fact},
        {"n": 2, "title": "Measurement protocol", "kind": "web", "url": "https://example.org/b",
         "snippet": "All instruments were reset before use."},
    ]
    for answer, expected in [
        (fact + " [1]", True),
        (f"Measured {quantity} was {value} {unit} [1].", True),
        (fact + " [2]", False),
        (fact.replace(value, "9" + value) + " [1]", False),
        (fact.replace(value, "-" + value) + " [1]", False),
        (fact.replace(" " + unit + ".", " mol.") + " [1]", False),
        (fact.replace("recorded", "did not record") + " [1]", False),
        (fact + " [1] It can run indefinitely.", False),
        ("Invented result inside `readings[1]`.", False),
        (fact.replace(subject, "valve") + " [1]", False),
        (fact + " [3]", False),
    ]:
        selected = cited_sources(answer, docs)
        assert bool(bind_spans(question, answer, selected, generated=True)) is expected, answer


def test_one_generic_word_cannot_support_a_multiterm_publication_request():
    unrelated = {"title": "Targeting cancer cells in mice", "n": 1}
    relevant = {"title": "Recent perovskite solar modules", "n": 2}
    rows = [unrelated, relevant]
    assert matching_evidence("Find papers on perovskite solar cells", rows) == [relevant]
    assert matching_evidence("Find papers on perovskite", [relevant]) == [relevant]


def test_changed_saved_answer_source_or_location_cannot_reuse_a_receipt():
    source = _source("Results 🔋. " + FACT)
    rows = number_sources([], [{**source, "evidence_spans": ["fabricated"], "evidence_digest": "forged"}])
    assert "evidence_spans" not in rows[0] and "evidence_digest" not in rows[0]
    answer = FACT + " [1]"
    assert cited_sources(answer, rows) == rows  # Legacy snapshots.
    issued = bind_spans("", answer, rows)
    assert issued and cited_sources(answer, issued) == issued
    assert not cited_sources(answer.replace("48", "480"), issued)
    for change in ({"snippet": "unrelated"}, {"url": "https://example.org/other"}, {"evidence_digest": None}):
        assert not cited_sources(answer, [{**issued[0], **change}])
    issued[0]["evidence_spans"][0]["start"] -= 1
    assert not cited_sources(answer, issued)


@pytest.mark.parametrize("wording", [
    "The battery didn't deliver 48 joules.",
    "The battery powered a capacitor that delivered 48 joules.",
    "A battery was unlikely to deliver 48 joules.",
    "The battery delivered 48 joules per minute.",
    "The battery was projected to deliver 48 joules.",
    "The battery delivered 48 joules ± 5 joules.",
    "The battery delivered −48 joules.",
])
def test_qualified_measurement_requires_its_original_context(wording):
    source = {**_source(wording), "n": 1}
    assert not bind_spans("What battery energy was measured?", "Measured energy was 48 joules [1].",
                          [source], generated=True)
    assert bind_spans("", wording + " [1]", [source])


@pytest.mark.parametrize("draft", [
    "The battery delivered 480 joules under load [1].",
    "The battery delivered 48 watts under load [1].",
    "The battery did not deliver 48 joules under load [1].",
    "The battery exploded [1].",
    "The battery was destroyed. The battery delivered 48 joules under load [1].",
    "An invented conclusion. See `values[1]`.",
    "See [[1]](https://other.example) for details.",
    "An invented conclusion. $v[1]$",
    "An invented conclusion.\n```\n[1]\n```",
    "The battery delivered 48 joules under load. [1]\nNo battery failed.",
])
def test_invalid_claim_never_reaches_the_stream_or_history(signed_in, monkeypatch, draft):
    _study(monkeypatch, [_source(FACT)], draft)
    saved = _ask(signed_in, research(signed_in), "How much energy did the battery deliver?")
    assert saved["content"] == FACT + " [1]"
    assert saved["model_provider"] == "extractive"


def test_verified_offset_identifies_the_actual_occurrence_after_unicode(signed_in, monkeypatch):
    prefix = "A control case used a different load 🔬. "
    _study(monkeypatch, [_source(prefix + FACT)], FACT + " [1]")
    saved = _ask(signed_in, research(signed_in), "How much energy did the battery deliver?")
    assert saved["model_provider"] != "extractive"
    source, = saved["sources"]
    span, = source["evidence_spans"]
    assert span["field"] == "snippet"
    assert span["start"] == len(prefix) and span["end"] == len(prefix + FACT)
    assert span["sha256"] == hashlib.sha256(FACT.encode()).hexdigest()
    assert span["kind"] == "excerpt"


def test_real_quote_cannot_point_at_an_unrelated_paper(signed_in, monkeypatch):
    _study(monkeypatch, [_source(FACT), _source("Insulation ratings were updated during testing.", "b")],
           FACT + " [2]")
    saved = _ask(signed_in, research(signed_in), "How much energy did the battery deliver?")
    assert saved["content"] == FACT + " [1]"
    assert [s["n"] for s in saved["sources"]] == [1]


@pytest.mark.parametrize("draft", ["", "SR-240 measured a temperature of 22 degrees. [1]"])
def test_neighboring_instrument_is_not_the_requested_measurement(signed_in, monkeypatch, draft):
    text = "SR-24 was offline. SR-240 measured a temperature of 22 degrees."
    _study(monkeypatch, [_source(text)], draft)
    saved = _ask(signed_in, research(signed_in), "What temperature was measured by SR-24?")
    assert saved["content"] == ABSTENTION and not saved["sources"]
