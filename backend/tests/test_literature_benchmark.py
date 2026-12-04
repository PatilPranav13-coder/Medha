"""Regressions for evidence quality through Medha's authenticated project API."""

import csv
import hashlib

import pytest

from fastapi.testclient import TestClient

from evals.literature.benchmark import citation_matches, evaluate, load_sources, write_review_sheet


def test_real_paper_reports_resolve_and_cover_reference_spans(signed_in: TestClient, tmp_path):
    result = evaluate(signed_in)
    metrics = result["metrics"]
    verified, total = metrics["citation_integrity"]
    assert verified == total and total > 0
    assert metrics["reference_evidence_recall"] == [6, 6]
    cases = {row["id"]: row for row in result["cases"]}
    assert cases["both-ratios"]["covered_sources"] == ["GW150914", "GW151226"]
    assert cases["unrelated"]["report_status"] == "insufficient_evidence"
    assert cases["unrelated"]["citations"] == []
    # A topical mention alone must earn no support credit.
    assert not any(c["contains_reference_span"] for c in cases["topical-unknown"]["citations"])
    assert result["human_review"] == "pending"

    sheet = tmp_path / "reviews.csv"
    write_review_sheet(result, sheet)
    with sheet.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert {row["case"] for row in rows} == set(cases)
    assert all(not row["reviewer"] and not row["judgment"] for row in rows)
    assert all(row["source_doi"].startswith("https://doi.org/") for row in rows if row["citation"])
    assert [row["returned_passage"] for row in rows if row["case"] == "unrelated"] == [""]


def test_ignoring_grammatical_matches_retains_scientific_terms(signed_in: TestClient):
    project = signed_in.post("/api/projects", json={"name": "Reference measurements"}).json()
    path = f"/api/projects/{project['id']}"
    for title, content in [("control", "The mass of the sample is 5 kg."), ("buffer", "pH 7.4")]:
        signed_in.post(
            path + "/documents", files={"file": (title + ".txt", content.encode(), "text/plain")}
        ).raise_for_status()
    report = signed_in.post(path + "/research/reports", json={"query": "What is the pH of the buffer?"})
    report.raise_for_status()
    assert [entry["filename"] for entry in report.json()["evidence"]] == ["buffer.txt"]


@pytest.mark.parametrize("change", ["wrong_document", "wrong_doi", "rewritten_quote", "wrong_hash"])
def test_citation_integrity_rejects_mismatched_source_and_self_consistent_fabrications(change):
    source = load_sources()["GW150914"]
    quote = source["text"].strip()
    url = "/api/projects/project/research/citations/doc/1"
    passage = {"passage": quote, "document_id": "doc", "page": None, "chunk": 1}
    entry = {
        **passage,
        "citation_path": url,
        "source_url": "https://doi.org/" + source["doi"],
        "source_sha256": source["sha256"],
        "passage_sha256": hashlib.sha256(quote.encode()).hexdigest(),
    }
    assert citation_matches(entry, source, url, passage)
    if change == "wrong_document":
        passage["document_id"] = "other"
    elif change == "wrong_doi":
        entry["source_url"] = "https://doi.org/another-source"
    elif change == "rewritten_quote":
        entry["passage"] = passage["passage"] = "An unsupported observation"
        entry["passage_sha256"] = hashlib.sha256(entry["passage"].encode()).hexdigest()
    else:
        entry["source_sha256"] = "0" * 64
    assert not citation_matches(entry, source, url, passage)
