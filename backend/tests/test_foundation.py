"""Offline checks for selecting and authenticating a single reviewed model."""
import asyncio
from dataclasses import replace
import json

import httpx
import pytest

from app import main
from app.api import conversations
from app.core.foundation import PROFILES
from app.services import ai
from .test_chat_readiness import mock_provider
from .test_chat_safety import completed


@pytest.fixture
def profile(monkeypatch):
    cfg = replace(ai.settings, ai_model="", ai_models=(), ai_provider="ollama", foundation_profile="qwen3-4b")
    for module in (ai, main, conversations):
        monkeypatch.setattr(module, "settings", cfg)
    return cfg.foundation


def test_only_known_local_model_can_be_selected(profile):
    assert ai.require_model() == profile.model
    assert ai.model_catalog()["models"] == [{"id": profile.model, "name": profile.model}]
    assert len({p.digest for p in PROFILES.values()}) == len(PROFILES)
    for key, entry in PROFILES.items():
        assert replace(ai.settings, foundation_profile=key).configured_models == (entry.model,)
        assert len(bytes.fromhex(entry.digest)) == 32
    with pytest.raises(ai.AIConfigurationError):
        ai.require_model("arbitrary:cloud")
    for invalid in ({"foundation_profile": "custom:cloud"}, {"ai_provider": "native"},
                    {"ai_provider": "openai-compatible"}, {"ai_models": (profile.model, "extra")},
                    {"ai_model": "different"}):
        with pytest.raises(ValueError):
            replace(ai.settings, **invalid)
    assert replace(ai.settings, foundation_profile="", ai_model="other").configured_models == ("other",)


def registry(profile, digest):
    return httpx.Response(200, json={"models": [{"name": profile.model, "digest": digest}]})


@pytest.mark.parametrize("changed", ["0"*64, None, ""])
def test_version_drift_blocks_chat_even_with_cached_ready_response(client, profile, monkeypatch, changed):
    calls = []

    def gateway(request):
        calls.append(request.method)
        assert request.method == "GET" and not request.content
        return registry(profile, profile.digest if len(calls) == 1 else changed)

    mock_provider(monkeypatch, gateway)
    assert client.get("/readyz").status_code == 200
    with pytest.raises(ai.AIProviderError, match="digest"):
        asyncio.run(ai.warm_default_model())
    assert calls == ["GET", "GET"]
    assert asyncio.run(ai.ChatReadiness().check()) == "model_mismatch"


def test_signed_chat_persists_digest(signed_in, profile, monkeypatch):
    def gateway(request):
        if request.method == "GET":
            return registry(profile, profile.digest)
        body = json.loads(request.content)
        assert body["model"] == profile.model
        return httpx.Response(200, json={"model": profile.model, "message": {"content": "OK"},
                                         "prompt_eval_count": 23, "eval_count": 1, "done": True})

    mock_provider(monkeypatch, gateway)
    chat = signed_in.post("/api/conversations", json={"mode": "chat"}).raise_for_status().json()
    url = "/api/conversations/" + chat["id"] + "/messages"
    answer, _ = completed(signed_in.post(url, json={"content": "Check this draft."}))
    row = signed_in.get(url).json()[-1]
    assert answer == "OK" and row["model_version"] == profile.digest
    assert row["input_tokens"] == 23 and row["output_tokens"] == 1


@pytest.mark.parametrize("fault", ["malformed", "other", "truncated", "error"])
def test_corrupt_stream_cannot_complete(signed_in, profile, monkeypatch, fault):
    def gateway(request):
        if request.method == "GET":
            return registry(profile, profile.digest)
        event = {"model": profile.model, "message": {"content": "partial"}, "done": fault != "truncated"}
        if fault == "other":
            event["model"] = "untrusted"
        if fault == "error":
            event["error"] = "internal details"
        return httpx.Response(200, text=("invalid\n" if fault == "malformed" else "") + json.dumps(event))

    mock_provider(monkeypatch, gateway)
    chat = signed_in.post("/api/conversations", json={"mode": "chat"}).raise_for_status().json()
    url = "/api/conversations/" + chat["id"] + "/messages"
    result = signed_in.post(url, json={"content": "Check this draft."}).text
    assert '"error":' in result and "internal details" not in result
    assert not [row for row in signed_in.get(url).json() if row["role"] == "assistant"]


def test_init_never_overwrites_settings_or_allows_extra_fields(tmp_path):
    from scripts.init_workspace import initialize
    path = tmp_path / ".env"
    with pytest.raises(ValueError):
        initialize(path, "qwen3-4b\nBAD=1")
    assert not path.exists()
    assert initialize(path, "qwen3-4b") == 0
    first = path.read_text()
    assert "MEDHA_FOUNDATION_PROFILE=qwen3-4b" in first and "MEDHA_AI_PROVIDER=ollama" in first
    assert "MEDHA_MODEL_NAME=medha-native" not in first
    assert path.stat().st_mode & 0o077 == 0
    assert initialize(path, "qwen25-7b") == 0 and path.read_text() == first
