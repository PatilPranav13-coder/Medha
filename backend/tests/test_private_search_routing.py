"""Signed-in search policy checks with no network or model access."""
from __future__ import annotations

import pytest
from app.agent.runtime import ToolError
from app.api import conversations, papers
from app.db import SessionLocal
from app.intelligence import orchestrator
from app.intelligence.models import IntelligenceTask
from fastapi.testclient import TestClient
from sqlalchemy import select

from .test_agent_tools_builtins import database as database
from .test_agent_tools_builtins import invoke, paper_runtime
from .test_chat_safety import completed
from .test_grounded_chat import research
from .test_intelligence_api import ROOT, preview, project, submit
from .test_intelligence_api import offline as offline


def forbidden(*_args, **_kwargs):
    pytest.fail("A private search reached retrieval or an external provider")


@pytest.fixture(autouse=True)
def forbid_catalogue(monkeypatch):
    monkeypatch.setattr(conversations, "search_pubmed", forbidden)


@pytest.mark.parametrize("search_mode", ["auto", "always"])
def test_private_topic_rejected_before_chat_or_preview(signed_in: TestClient, monkeypatch, search_mode: str):
    path = research(signed_in)
    monkeypatch.setattr(conversations, "retrieve_context", forbidden)
    monkeypatch.setattr(orchestrator, "references", forbidden)
    # Check a configured secret that has no obvious credential-shaped prefix.
    secret = "synthetic-contact-field"
    monkeypatch.setenv("MEDHA_AI_API_KEY", secret)
    for prompt in (
        "Find papers on my unpublished trial ABC-431",
        "Find PubMed research papers on our lab measurements",
        "Find papers on please, remember our calibration coefficient",
        "Find papers about " + secret,
        "Find papers about Bearer " + "X" * 20,
    ):
        for url, field in ((path, "content"), (ROOT, "prompt")):
            result = signed_in.post(url, json={field: prompt, "search_mode": search_mode})
            assert result.status_code == 422
            assert prompt not in result.text and secret not in result.text
    assert signed_in.get(path).json() == []
    with SessionLocal() as db:
        assert db.scalar(select(IntelligenceTask.id)) is None


def test_public_lookup_check_tracks_chat_and_code_routes(signed_in: TestClient):
    path = research(signed_in)
    for question in ("What is my client identifier?", "Debug code for our client."):
        for url, field in ((ROOT, "prompt"), (path, "content")):
            response = signed_in.post(url, json={field: question, "search_mode": "always"})
            assert response.status_code == 422
    # Auto skips code help, so a private workspace coding task can still be planned.
    local = preview(signed_in, "Debug code for our client.", search_mode="auto")
    assert local["workflow"] == "code"


def test_resend_and_regenerate_apply_new_search_choice(signed_in: TestClient):
    path = research(signed_in)
    prompt = "Find papers on my unpublished trial ABC-431"
    completed(signed_in.post(path, json={"content": prompt, "search_mode": "always", "web_search": False}))
    original = signed_in.get(path).json()
    for message, action in zip(original, ("resend", "regenerate"), strict=True):
        result = signed_in.post(f"{path}/{message['id']}/{action}", json={"search_mode": "always"})
        assert result.status_code == 422
        assert signed_in.get(path).json() == original


def test_preview_retains_private_workspace_requests(signed_in: TestClient):
    # A publication request with external search off can still use local records.
    question = "Find papers on my unpublished trial ABC-431"
    item = preview(signed_in, question, search_mode="off")
    assert submit(signed_in, item, question)["status"] == "completed"
    # A direct question about a private observation also stays local on Always.
    observation = "What did we record in our lab notebook?"
    item = preview(signed_in, observation, search_mode="always")
    assert submit(signed_in, item, observation)["status"] == "completed"
    # The web toggle has no effect on engineering review and private memory.
    item = preview(signed_in, "Calculate efficiency in our private trial.", project_id=project(signed_in),
                   search_mode="always")
    assert item["workflow"] == "engineering" and item["reason"] == "choose_lab_tool_and_inputs"
    command = "Remember that I prefer technical reports."
    assert preview(signed_in, command, search_mode="always")["provider"] == "memory"


def test_public_search_forwards_only_the_public_topic(signed_in: TestClient, monkeypatch):
    calls: list[str] = []

    async def lookup(topic: str) -> list[dict]:
        calls.append(topic)
        return []

    monkeypatch.setattr(conversations, "search_academic", lookup)
    monkeypatch.setattr(conversations, "search_preprints", lookup)
    prompt = "Find papers on ultrasonic sensors"
    item = preview(signed_in, prompt, search_mode="auto")
    assert not calls
    assert submit(signed_in, item, prompt)["status"] == "completed"
    assert calls == ["ultrasonic sensors", "ultrasonic sensors"]


def test_paper_search_checks_extracted_topic_before_discovery(signed_in: TestClient, monkeypatch):
    monkeypatch.setattr(papers, "discover", forbidden)
    query = "Find papers on please, remember our calibration coefficient"
    for pubmed in (False, True):
        result = signed_in.post("/api/papers/search", json={"query": query, "pubmed": pubmed})
        assert result.status_code == 422 and query not in result.text


def test_preapproved_paper_tool_cannot_disclose_private_queries(database):
    runtime, run, requests, configurations = paper_runtime(database, forbidden)
    for query in ("my unpublished trial ABC-431", "Find papers on remember our calibration coefficient"):
        with pytest.raises(ToolError, match="invalid_arguments"):
            invoke(database, runtime, run, "paper_search", {"query": query})
    assert requests == configurations == []
