"""Exercise the research API and score the excerpts returned for fixed questions."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from fastapi.testclient import TestClient

FIXTURES = Path(__file__).resolve().parent


def load_sources() -> dict:
    sources = {}
    for source in json.loads((FIXTURES / "sources.json").read_text(encoding="utf-8")):
        data = (FIXTURES / source["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != source["sha256"]:
            raise ValueError(f"Source excerpt changed: {source['file']}")
        sources[source["id"]] = dict(source, text=data.decode("utf-8"))
    return sources


def citation_matches(entry: dict, source: dict | None, url: str, resolved: dict) -> bool:
    """Check both ends of the private citation against the independently pinned original."""
    passage = entry["passage"]
    return bool(
        source
        and passage
        and url == entry["citation_path"]
        and all(resolved.get(k) == entry[k] for k in ("document_id", "chunk", "page", "passage"))
        and entry["source_url"] == "https://doi.org/" + source["doi"]
        and entry["source_sha256"] == source["sha256"]
        and entry["passage_sha256"] == hashlib.sha256(passage.encode()).hexdigest()
        and passage in source["text"]
    )


def evaluate(client: TestClient) -> dict:
    """Use an authenticated local client. Only question text goes into report requests."""
    sources = load_sources()
    cases = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))
    project = client.post("/api/projects", json={"name": "Gravitational-wave evidence review"})
    project.raise_for_status()
    path = f"/api/projects/{project.json()['id']}"
    source_by_document = {}
    for source in sources.values():
        uploaded = client.post(
            path + "/documents",
            files={"file": (source["file"], source["text"].encode(), "text/plain")},
            data={"source_url": "https://doi.org/" + source["doi"], "license_label": source["license"]},
        )
        uploaded.raise_for_status()
        source_by_document[uploaded.json()["id"]] = source

    results = []
    for case in cases:
        for source_id, span in case["support"].items():
            if not span or span not in sources[source_id]["text"]:
                raise ValueError(f"Invalid reference span in {case['id']}")
        response = client.post(path + "/research/reports", json={"query": case["question"], "use_semantic": False})
        response.raise_for_status()
        report = response.json()
        endpoint = path + "/research/reports/" + report["id"]
        saved = client.get(endpoint)
        saved.raise_for_status()
        exported = client.get(endpoint + "/export")
        exported.raise_for_status()
        if saved.json() != report or report["report_sha256"] not in exported.text:
            raise ValueError("Stored and exported report versions disagree")

        citations = []
        covered = set()
        for entry in report["evidence"]:
            document = entry["document_id"]
            source = source_by_document.get(document)
            url = f"{path}/research/citations/{document}/{entry['chunk']}"
            # Resolve only the known project route, never an arbitrary URL in a report.
            resolved = client.get(url)
            passage = entry["passage"]
            source_id = source["id"] if source else None
            resolved_passage = resolved.json() if resolved.status_code == 200 else {}
            valid = citation_matches(entry, source, url, resolved_passage)
            span = case["support"].get(source_id)
            supports = bool(valid and span and span in passage)
            if supports:
                covered.add(source_id)
            citations.append(
                {
                    "citation": entry["citation"],
                    "source": source_id,
                    "quote": passage,
                    "integrity_ok": valid,
                    "contains_reference_span": supports,
                }
            )
        results.append(
            {
                **case,
                "report_status": report["status"],
                "method": report["retrieval"]["method"],
                "citations": citations,
                "covered_sources": sorted(covered),
            }
        )

    citations = [c for row in results for c in row["citations"]]
    unsupported = [row for row in results if not row["support"]]
    single = [row for row in results if len(row["support"]) == 1]
    return {
        "benchmark": "medha-literature-evidence-v1",
        "human_review": "pending",
        "sources": [{k: v for k, v in s.items() if k != "text"} for s in sources.values()],
        "metrics": {
            "first_supporting_citation_for_single_source_questions": [
                sum(bool(row["citations"]) and row["citations"][0]["contains_reference_span"] for row in single),
                len(single),
            ],
            "citation_integrity": [sum(c["integrity_ok"] for c in citations), len(citations)],
            "citation_support_precision": [sum(c["contains_reference_span"] for c in citations), len(citations)],
            "reference_evidence_recall": [
                sum(len(r["covered_sources"]) for r in results),
                sum(len(r["support"]) for r in results),
            ],
            "unsupported_abstention": [
                sum(r["report_status"] == "insufficient_evidence" and not r["citations"] for r in unsupported),
                len(unsupported),
            ],
        },
        "cases": results,
    }


def write_review_sheet(results: dict, output: Path) -> None:
    """Give reviewers the passages without pre-filling their judgments from the gold labels."""
    references = {source["id"]: "https://doi.org/" + source["doi"] for source in results["sources"]}
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "case",
                "question",
                "report_status",
                "citation",
                "source_doi",
                "returned_passage",
                "reviewer",
                "judgment",
                "notes",
            ]
        )
        for case in results["cases"]:
            for citation in case["citations"]:
                writer.writerow(
                    [
                        case["id"],
                        case["question"],
                        case["report_status"],
                        citation["citation"],
                        references.get(citation["source"], ""),
                        citation["quote"],
                        "",
                        "",
                        "",
                    ]
                )
            if not case["citations"]:
                writer.writerow([case["id"], case["question"], case["report_status"], "", "", "", "", "", ""])
