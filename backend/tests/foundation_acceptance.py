"""Explicit signed-in smoke check for a local, preinstalled Ollama model."""
from dataclasses import replace
import os

import pytest

from app import main
from app.api import conversations
from app.services import ai
from .test_chat_safety import completed


@pytest.fixture
def installed(monkeypatch):
    cfg = replace(ai.settings, foundation_profile=os.environ["MEDHA_CHECK_PROFILE"],
                  ai_provider="ollama", ai_base_url="http://127.0.0.1:11434",
                  ai_model="", ai_models=(), ai_api_key="", max_output_tokens=96,
                  model_context_tokens=8192)
    assert cfg.foundation
    for module in (main, ai, conversations):
        monkeypatch.setattr(module, "settings", cfg)
    return cfg.foundation


def test_local_chat(installed, signed_in):
    assert signed_in.get("/readyz").raise_for_status().json()["chat"] == "registered"
    chat = signed_in.post("/api/conversations", json={"mode": "chat"}).raise_for_status().json()
    url = "/api/conversations/" + chat["id"] + "/messages"
    for prompt in ("The notebook label is Larch-62. Please acknowledge briefly.",
                   "Repeat only the label I gave you earlier in this chat."):
        response = signed_in.post(url, json={"content": prompt, "search_mode": "off", "contribute_to_pool": False})
        text, end = completed(response)
        assert text.strip() and end["model_provider"] == "ollama" and end["model"] == installed.model
    rows = [row for row in signed_in.get(url).json() if row["role"] == "assistant"]
    assert len(rows) == 2 and all(row["model_version"] == installed.digest for row in rows)
    assert "larch-62" in rows[-1]["content"].lower()

    # A private notebook lookup requires project evidence, even if the chat
    # history contains a plausible answer. Keep this distinct from recall.
    response = signed_in.post(url, json={"content": "What was my notebook label? Give only the label.",
                                         "search_mode": "off", "contribute_to_pool": False})
    answer, end = completed(response)
    assert end["model_provider"] == "extractive" and "larch-62" not in answer.lower()
