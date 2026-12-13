"""Run the seven INT-01 examples through authenticated preview, dispatch and observation."""
from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path

import pytest
from app.api import conversations
from app.db import SessionLocal
from app.factory import router as factory
from app.gateway import profiles, service
from app.gateway.adapters import ProviderAdapter
from app.gateway.models import ModelProfile
from app.intelligence.contracts import Receipt
from app.services.ai import UsageCallback
from fastapi.testclient import TestClient

_TASKS = "/api/intelligence/tasks"
_CASES = Path(__file__).resolve().parents[2] / "evals" / "intelligence" / "cases.json"
_PROMPTS = {row["id"]: row["prompt"] for row in json.loads(_CASES.read_text(encoding="utf-8"))}


@pytest.fixture
def project(signed_in: TestClient, monkeypatch: pytest.MonkeyPatch) -> str:
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("The offline acceptance suite attempted an external call.")

    for name in ("MEDHA_INTELLIGENCE_GATEWAY", "MEDHA_INTELLIGENCE_CLASSIFIER", "MEDHA_INTELLIGENCE_BENCHMARKS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(conversations, "_public_sources", forbidden)
    monkeypatch.setattr(conversations, "stream_chat", forbidden)
    monkeypatch.setattr(ProviderAdapter, "stream", forbidden)
    return signed_in.post("/api/projects", json={"name": "INT-01"}).raise_for_status().json()["id"]


def _preview(client: TestClient, project: str, case: str, intent: str, workflow: str) -> Receipt:
    body = {"prompt": _PROMPTS[case], "project_id": project}
    preview = Receipt.model_validate(client.post(_TASKS, json=body).raise_for_status().json())
    assert (preview.task.intent, preview.workflow) == (intent, workflow)
    assert preview.project_id == preview.context.project_id == project
    assert preview.run_id is None and preview.conversation_id is None
    assert preview.answer is None and preview.verification.kind == "none"
    assert Receipt.model_validate(client.get(f"{_TASKS}/{preview.id}").raise_for_status().json()) == preview
    return preview


def _dispatch(client: TestClient, preview: Receipt, case: str) -> Receipt:
    assert preview.status == "planned"
    path = f"{_TASKS}/{preview.id}"
    response = client.post(path + "/dispatch", json={"prompt": _PROMPTS[case]}).raise_for_status()
    result = Receipt.model_validate(response.json())
    assert (result.id, result.task, result.workflow) == (preview.id, preview.task, preview.workflow)
    assert Receipt.model_validate(client.get(path).raise_for_status().json()) == result
    return result


@pytest.mark.parametrize(
    ("case", "intent", "workflow", "answer"),
    [
        ("transformer", "chat", "chat", "A transformer uses attention to relate tokens in a sequence."),
        ("debugging", "coding", "code",
         "import pdb\n\ndef debug(function, *args):\n    return pdb.runcall(function, *args)"),
    ],
)
def test_conversation_handoff(
    signed_in: TestClient, project: str, monkeypatch: pytest.MonkeyPatch,
    case: str, intent: str, workflow: str, answer: str,
) -> None:
    async def chat(
        messages: list[dict[str, str]], model: str, on_usage: UsageCallback | None = None,
    ) -> AsyncIterator[str]:
        assert model == "test-model" and messages[-1]["content"].endswith(_PROMPTS[case])
        assert on_usage is not None
        on_usage(123, 24)
        yield answer

    monkeypatch.setattr(conversations, "stream_chat", chat)
    preview = _preview(signed_in, project, case, intent, workflow)
    assert preview.model_profile == "test-model" and preview.provider == "ollama"
    result = _dispatch(signed_in, preview, case)
    assert result.status == "completed" and result.answer == answer
    assert result.verification.kind == "message" and result.verification.passed is None
    assert (result.usage.input_tokens, result.usage.output_tokens) == (123, 24)
    path = f"/api/conversations/{result.conversation_id}/messages"
    question, response = signed_in.get(path).raise_for_status().json()
    assert question["content"] == _PROMPTS[case]
    assert response["id"] == result.verification.message_id and response["content"] == answer


def test_research_cites_the_owners_project_document(signed_in: TestClient, project: str) -> None:
    passage = "The new battery technology in this experiment uses a solid electrolyte."
    upload = signed_in.post(f"/api/projects/{project}/documents", files={"file": ("trial.txt", passage.encode())})
    document_id = upload.raise_for_status().json()["id"]
    preview = _preview(signed_in, project, "battery", "research", "research")
    assert preview.provider == "extractive" and preview.context.document_ids == [document_id]
    result = _dispatch(signed_in, preview, "battery")
    assert result.status == "completed" and result.answer == passage + " [1]"
    assert result.verification.kind == "citations" and result.verification.passed is True
    assert result.verification.source_numbers == [1] and result.usage.tools == ["project file"]
    path = f"/api/conversations/{result.conversation_id}/messages"
    source, = signed_in.get(path).raise_for_status().json()[-1]["sources"]
    assert signed_in.get(source["url"]).raise_for_status().json()["passage"] == passage


def test_website_queues_one_factory_run_without_claiming_a_build(
    signed_in: TestClient, project: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    for module in (profiles, service, factory):
        monkeypatch.setattr(module, "settings", replace(
            module.settings, agent_enabled=True, agent_daily_tokens=100_000, agent_daily_cost_usd="10",
            agent_global_daily_tokens=200_000, agent_global_daily_cost_usd="20",
        ))
    monkeypatch.delenv("MEDHA_FACTORY_SCHEMA_PROFILES", raising=False)
    with SessionLocal.begin() as db:
        db.add(ModelProfile(
            id="fixture-planner", provider="openai_compat", base_url="http://127.0.0.1:8999/v1",
            model="fixture", enabled=True, tier="standard", context_window=32_768, max_output_tokens=4096,
        ))
    preview = _preview(signed_in, project, "website", "software", "factory")
    assert preview.provider == "gateway" and preview.model_profile == "fixture-planner"
    result = _dispatch(signed_in, preview, "website")
    assert result.status == "queued" and result.run_id and result.conversation_id is None
    assert result.verification.kind == "build" and result.verification.passed is None
    assert result.usage.gateway_calls == 0 and result.usage.charged_tokens == 0
    path = f"/api/projects/{project}/factory"
    queued, = signed_in.get(path).raise_for_status().json()
    assert queued["id"] == result.run_id and queued["status"] == "queued"
    run = signed_in.get(f"{path}/{result.run_id}").raise_for_status().json()
    assert run["description"] == _PROMPTS["website"] and run["model"] == preview.model_profile
    assert run["platforms"] == ["web"] and not run["build_history"] and not run["tasks"]


@pytest.mark.parametrize(("case", "intent"), [("robot", "robotics"), ("linux", "os"), ("language-model", "training")])
def test_missing_execution_environment_does_not_fall_back_to_chat(
    signed_in: TestClient, project: str, case: str, intent: str,
) -> None:
    preview = _preview(signed_in, project, case, intent, intent)
    assert preview.status == "unsupported" and preview.reason == f"{intent}_environment_unavailable"
    assert preview.model_profile is None and preview.provider is None
    path = f"{_TASKS}/{preview.id}"
    assert signed_in.post(path + "/dispatch", json={"prompt": _PROMPTS[case]}).status_code == 409
    assert Receipt.model_validate(signed_in.get(path).raise_for_status().json()) == preview
