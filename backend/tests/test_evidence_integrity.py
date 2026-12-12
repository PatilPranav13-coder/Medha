"""Exercise the shared retrieval boundary through signed-in workspace requests."""
from dataclasses import replace
from urllib.parse import parse_qs, urlsplit

import pytest
from sqlalchemy import select

from app.db import SessionLocal
from app.models import Document, DocumentChunk, Memory
from app.services import retrieval

from .test_grounded_chat import research
from .test_research_reports import source


@pytest.fixture
def indexed(signed_in, monkeypatch):
    project = signed_in.post("/api/projects", json={"name": "Impedance study"}).json()["id"]
    path = f"/api/projects/{project}"
    doc = source(signed_in, path, "meter.txt", "The impedance was 70 ohms.")
    with SessionLocal.begin() as db:
        chunk = db.scalars(select(DocumentChunk)).one()
        chunk.embedding = [1.0, 0.0]
        chunk.embedding_model = "fixture"
    monkeypatch.setattr(retrieval, "settings", replace(retrieval.settings, embedding_model="fixture"))
    return project, path, doc["id"]


def test_indexing_a_file_does_not_opt_chat_queries_into_embedding(signed_in, indexed, monkeypatch):
    project, path, _ = indexed
    calls = []

    async def embed(texts):
        calls.append(texts)
        return [[1.0, 0.0]]

    monkeypatch.setattr(retrieval, "embed_texts", embed)
    messages = research(signed_in, project)
    signed_in.post(messages, json={"content": "What impedance did we record?"}).raise_for_status()
    assert "70 ohms" in signed_in.get(messages).json()[-1]["content"]
    assistant = signed_in.get(messages).json()[-1]["id"]
    signed_in.post(f"{messages}/{assistant}/regenerate", json={}).raise_for_status()
    assert calls == []
    search = path + "/research/search"
    assert signed_in.post(search, json={"query": "impedance", "use_semantic": "yes"}).status_code == 422
    assert calls == []
    signed_in.post(search, json={"query": "impedance", "use_semantic": True}).raise_for_status()
    assert calls == [["impedance"]]


@pytest.mark.parametrize("endpoint", ["search", "reports"])
@pytest.mark.parametrize("provider_result", [[], [[1.0, 0.0]]])
def test_delete_during_embedding_never_returns_or_saves_stale_text(
    signed_in, indexed, monkeypatch, endpoint, provider_result,
):
    _, path, document_id = indexed

    async def remove_document(_texts):
        with SessionLocal.begin() as db:
            db.delete(db.get(Document, document_id))
        return provider_result

    monkeypatch.setattr(retrieval, "embed_texts", remove_document)
    response = signed_in.post(path + "/research/" + endpoint, json={"query": "impedance", "use_semantic": True})
    response.raise_for_status()
    data = response.json()
    assert "70 ohms" not in response.text
    if endpoint == "search":
        assert data["passages"] == [] and data["indexed_passages"] == 0
        assert data["method"] == "local_bm25"
    else:
        assert data["evidence"] == [] and data["status"] == "insufficient_evidence"


@pytest.mark.parametrize("issue", ["wrong_project", "duplicate"])
def test_mislabeled_or_ambiguous_chunks_cannot_be_quoted(signed_in, indexed, issue):
    project, path, document_id = indexed
    other = signed_in.post("/api/projects", json={"name": "Separate study"}).json()["id"]
    with SessionLocal.begin() as db:
        if issue == "wrong_project":
            db.get(Document, document_id).project_id = other
        else:
            row = db.scalars(select(DocumentChunk)).one()
            db.add(DocumentChunk(document_id=document_id, user_id=row.user_id, project_id=project,
                                 chunk_index=0, content="A second impedance."))
    for endpoint in ("/evidence", "/research/search", "/research/reports"):
        result = signed_in.post(path + endpoint, json={"query": "impedance"})
        assert result.status_code == 409
        assert "70 ohms" not in result.text and "meter.txt" not in result.text
    citation = signed_in.get(path + f"/research/citations/{document_id}/1")
    assert citation.status_code in {404, 409} and "70 ohms" not in citation.text
    assert signed_in.get(path + "/research/reports").json() == []
    messages = research(signed_in, project)
    assert signed_in.post(messages, json={"content": "What impedance did we record?"}).status_code == 409


def test_report_reader_opens_exact_passage_even_on_same_page(signed_in, indexed):
    _, path, _ = indexed
    doc = source(signed_in, path, "study.txt", "Initial measurements. " * 60 + "Turbidity was 45 NTU.")
    report = signed_in.post(path + "/research/reports", json={"query": "turbidity"}).json()
    hit = report["evidence"][0]
    assert hit["document_id"] == doc["id"] and hit["chunk"] > 1
    assert parse_qs(urlsplit(hit["reader_path"]).query)["chunk"] == [str(hit["chunk"])]
    assert signed_in.get(hit["citation_path"]).json()["passage"] == hit["passage"]


@pytest.mark.parametrize("vector", [[0.0, 0.0], [1.0], [float("nan"), 0.0], [True, 0], [10**500, 0]])
def test_invalid_or_incompatible_vectors_report_lexical_fallback(signed_in, indexed, monkeypatch, vector):
    _, path, _ = indexed

    async def embed(_texts):
        return [vector]

    monkeypatch.setattr(retrieval, "embed_texts", embed)
    response = signed_in.post(path + "/research/search", json={"query": "impedance", "use_semantic": True})
    result = response.raise_for_status().json()
    assert result["method"] == "local_bm25" and result["embedding_model"] is None
    assert result["fallback_reason"] and result["passages"][0]["passage"] == "The impedance was 70 ohms."


def test_memory_ranking_accepts_pgvector_results_without_a_boolean_cast(signed_in, indexed):
    from pgvector import Vector
    from pgvector.sqlalchemy import Vector as VectorColumn
    from sqlalchemy.dialects.postgresql import dialect

    class NoTruthValue(list[float]):
        def __bool__(self):
            raise AssertionError("Check the vector length explicitly.")

    # pgvector 0.5.1 returns a list. Also exercise array-like values that
    # reject implicit truth tests, without requiring an optional math package.
    decoded = VectorColumn(2).result_processor(dialect(), None)(Vector([1.0, 0.0]))
    project, _, _ = indexed
    with SessionLocal.begin() as db:
        user_id = db.scalars(select(Document)).one().user_id
        memory = Memory(user_id=user_id, project_id=project, label="Lab", content="Record",
                        embedding_model="fixture")
        db.add(memory)
        db.flush()
        for embedding in (decoded, NoTruthValue(decoded)):
            memory.embedding = embedding
            assert retrieval.retrieve_memories(db, user_id, project, "study", query_embedding=[1.0, 0.0]) == [memory]
        db.expunge(memory)


def test_signed_numbers_and_scientific_identifiers_survive_ranking(signed_in, indexed):
    _, path, _ = indexed
    source(signed_in, path, "warm.txt", "Reading SR-240 at +7 degrees.")
    cold = source(signed_in, path, "cold.txt", "Reading SR‑24 at −7 degrees.")
    for query in ("-7", "SR-24", "SR–24"):
        hits = signed_in.post(path + "/evidence", json={"query": query}).raise_for_status().json()
        assert [hit["document_id"] for hit in hits] == [cold["id"]]
    assert retrieval._terms("1 .5 −.5 -12.3 +12.3 C++") == {
        "1": 1, ".5": 1, "-.5": 1, "-12.3": 1, "12.3": 1, "c++": 1,
    }


def test_evidence_limit_has_an_explicit_response_in_chat(signed_in, indexed, monkeypatch):
    project, _, _ = indexed

    def oversized(*_args):
        raise retrieval.EvidenceLimitError("Too many passages.")

    monkeypatch.setattr(retrieval, "_project_chunks", oversized)
    messages = research(signed_in, project)
    response = signed_in.post(messages, json={"content": "What impedance did we record?"})
    assert response.status_code == 413
    assert signed_in.get(messages).json() == []


def test_extract_does_not_attribute_a_nearby_instruments_value_to_the_requested_id(signed_in, indexed):
    project, path, _ = indexed
    source(signed_in, path, "SR-24.txt",
           "The SR-240 recorded a voltage of 89 volts. The SR-24 recorded a voltage of 19 volts.")
    messages = research(signed_in, project)
    signed_in.post(messages, json={"content": "What voltage did we record for SR-24?"}).raise_for_status()
    answer = signed_in.get(messages).json()[-1]["content"]
    assert "19 volts" in answer and "89 volts" not in answer


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, -1), (10, 10)])
def test_chunking_rejects_invalid_windows(size, overlap):
    with pytest.raises(ValueError):
        retrieval.split_into_chunks("passage", size, overlap)


def test_rank_opposite_signed_temperatures_and_distinguish_instruments():
    """Synthetic retrieval panel. Test the first result and exact sentence attribution."""
    from app.services.chat_evidence import extract_answer, matching_evidence

    chunks = [DocumentChunk(document_id=f"{number:02d}-{label}", chunk_index=0,
                            content=f"Temperature was {mark}{number} degrees.")
              for number in range(1, 26) for label, mark in (("positive", ""), ("negative", "−"))]
    for number in range(1, 26):
        for sign, label in (("-", "negative"), ("+", "positive")):
            scores = retrieval._rank_lexical(chunks, f"Temperature {sign}{number}")
            assert scores[0][1].document_id == f"{number:02d}-{label}"
        query = f"What voltage was recorded for XR-{number}?"
        text = (f"The XR-{number}0 recorded a voltage of 89 volts. "
                f"The XR-{number} recorded a voltage of 19 volts.")
        sources = [{"kind": "project file", "title": "Measurements", "snippet": text, "n": 1, "url": "lab"}]
        answer = extract_answer(query, matching_evidence(query, sources))
        assert "19 volts" in answer and "89 volts" not in answer
