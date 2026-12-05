"""Authenticated profile discovery preserves the existing model API contracts."""
from __future__ import annotations

import json
import secrets
from dataclasses import replace
from decimal import Decimal

import pytest

from . import signup_details

from app.db import SessionLocal
from app.gateway.models import ModelProfile, UserModelAllowance
from app.gateway.profiles import seed_profiles, validate_profile


def _profile(profile_id: str, **changes) -> dict:
    return {
        "id": profile_id, "provider": "openai_compat", "base_url": "https://fixture.invalid/v1",
        "model": "fixture-model", "api_key_env": "", "context_window": 8192,
        "max_output_tokens": 128, "input_price_per_million": "0",
        "output_price_per_million": "0", "supports_tools": True,
        "supports_streaming": True, "tier": "cheap", "enabled": True, **changes,
    }


def _flags(monkeypatch, *, enabled=True, frontier=False) -> None:
    from app import main
    from app.api import platform
    from app.gateway import profiles

    for module in (main, platform, profiles):
        monkeypatch.setattr(module, "settings", replace(module.settings,
            agent_enabled=enabled, frontier_enabled=frontier))


def _store(*profiles: dict) -> None:
    with SessionLocal() as db:
        db.add_all(ModelProfile(**validate_profile(value)) for value in profiles)
        db.commit()


def _allow(user_id: str, *, ids=(), tier="standard", preferred=None) -> None:
    with SessionLocal() as db:
        db.add(UserModelAllowance(user_id=user_id, profile_ids=list(ids), max_tier=tier,
            preferred_profile_id=preferred, daily_tokens=100_000,
            daily_cost_usd=Decimal("10")))
        db.commit()


def test_models_and_profile_checks_require_authentication(client, monkeypatch):
    _flags(monkeypatch)
    _store(_profile("private-profile"))
    for path, method in (("/api/models", "get"), ("/api/models/verify", "post"),
                         ("/api/models/verify?profile_id=private-profile", "post")):
        assert getattr(client, method)(path).status_code == 401


def test_disabled_gateway_preserves_legacy_catalog_without_exposing_profiles(signed_in, monkeypatch):
    _flags(monkeypatch, enabled=False)
    _store(_profile("operator-profile"))
    response = signed_in.get("/api/models")
    assert response.status_code == 200
    result = response.json()
    assert result["provider"] == "ollama"
    assert result["configured"] is True
    assert result["models"] == [{"id": "test-model", "name": "test-model"}]
    assert result["embeddings"] == {"configured": False, "model": ""}
    assert result.get("gateway", {}).get("profiles", []) == []
    assert "operator-profile" not in response.text
    assert signed_in.post("/api/models/verify?profile_id=operator-profile").status_code == 404


def test_catalog_adds_only_permitted_profiles_without_changing_chat_choices(signed_in, monkeypatch):
    _flags(monkeypatch)
    user_id = signed_in.get("/api/auth/me").json()["id"]
    _store(_profile("allowed-cheap"), _profile("allowed-standard", tier="standard"),
           _profile("excluded-by-owner"), _profile("disabled", enabled=False),
           _profile("frontier", tier="frontier"))
    _allow(user_id, ids=("allowed-cheap", "allowed-standard", "disabled", "frontier"), tier="frontier")
    response = signed_in.get("/api/models")
    assert response.status_code == 200
    result = response.json()
    assert result["models"] == [{"id": "test-model", "name": "test-model"}]
    assert {row["id"] for row in result["gateway"]["profiles"]} == {"allowed-cheap", "allowed-standard"}
    for profile in result["gateway"]["profiles"]:
        assert profile["live_verified"] is False
        assert "base_url" not in profile and "api_key_env" not in profile
    for profile_id in ("excluded-by-owner", "disabled", "frontier", "missing"):
        assert signed_in.post("/api/models/verify", params={"profile_id": profile_id}).status_code == 404


def test_frontier_requires_global_flag_and_owner_allowance(signed_in, monkeypatch):
    _store(_profile("frontier-profile", tier="frontier"))
    _flags(monkeypatch, frontier=True)
    # The default owner allowance is standard, even with the global flag on.
    assert signed_in.get("/api/models").json()["gateway"]["profiles"] == []
    assert signed_in.post("/api/models/verify?profile_id=frontier-profile").status_code == 404
    user_id = signed_in.get("/api/auth/me").json()["id"]
    _allow(user_id, tier="frontier")
    assert [row["id"] for row in signed_in.get("/api/models").json()["gateway"]["profiles"]] == ["frontier-profile"]
    _flags(monkeypatch, frontier=False)
    assert signed_in.get("/api/models").json()["gateway"]["profiles"] == []


def test_profile_allowance_is_resolved_from_current_owner(signed_in, monkeypatch):
    _flags(monkeypatch)
    _store(_profile("owner-a"), _profile("owner-b"))
    first = signed_in.get("/api/auth/me").json()["id"]
    _allow(first, ids=("owner-a",))
    assert [row["id"] for row in signed_in.get("/api/models").json()["gateway"]["profiles"]] == ["owner-a"]
    signed_in.post("/api/auth/logout")
    response = signed_in.post("/api/auth/register", json=signup_details("other-gateway@example.com", "another-local-test-password"))
    assert response.status_code == 201
    second = signed_in.get("/api/auth/me").json()["id"]
    _allow(second, ids=("owner-b",))
    assert [row["id"] for row in signed_in.get("/api/models").json()["gateway"]["profiles"]] == ["owner-b"]
    assert signed_in.post("/api/models/verify", params={"profile_id": "owner-a", "user_id": first}).status_code == 404


def test_profile_verify_checks_configuration_without_network_or_key_disclosure(signed_in, monkeypatch, caplog):
    from app.services import native_model
    import httpx

    _flags(monkeypatch)
    env_name = "MEDHA_GATEWAY_TEST_CREDENTIAL"
    credential = secrets.token_urlsafe(32)
    monkeypatch.setenv(env_name, credential)
    _store(_profile("configured-profile", api_key_env=env_name))

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Configuration inspection must not perform inference or load weights")

    monkeypatch.setattr(httpx, "AsyncClient", forbidden)
    monkeypatch.setattr(native_model, "verify_native", forbidden)
    response = signed_in.post("/api/models/verify?profile_id=configured-profile")
    assert response.status_code == 200
    assert response.json()["id"] == "configured-profile"
    assert response.json()["credential_configured"] is True
    assert response.json()["live_verified"] is False
    catalog = signed_in.get("/api/models")
    assert credential not in response.text + catalog.text + caplog.text
    assert env_name not in response.text + catalog.text
    monkeypatch.delenv(env_name)
    response = signed_in.post("/api/models/verify?profile_id=configured-profile")
    assert response.status_code == 200
    assert response.json()["credential_configured"] is False
    assert response.json()["live_verified"] is False


@pytest.mark.parametrize("provider", ["openai_responses", "anthropic_messages"])
def test_hosted_provider_without_credential_name_is_reported_unconfigured(signed_in, monkeypatch, provider):
    _flags(monkeypatch)
    _store(_profile("missing-credential", provider=provider, api_key_env=""))
    response = signed_in.post("/api/models/verify?profile_id=missing-credential")
    assert response.status_code == 200
    assert response.json()["credential_configured"] is False
    assert response.json()["live_verified"] is False
    assert signed_in.get("/api/models").json()["gateway"]["profiles"][0]["credential_configured"] is False


def test_known_environment_credential_cannot_be_saved_as_model_identifier(monkeypatch):
    credential = secrets.token_urlsafe(32)
    monkeypatch.setenv("MEDHA_AUTH_SECRET", credential)
    with pytest.raises(ValueError):
        validate_profile(_profile("profile", model=credential))


def test_seed_cannot_copy_another_configured_profile_credential_into_metadata(signed_in, tmp_path, monkeypatch):
    credential = secrets.token_urlsafe(32)
    env_name = "MEDHA_OTHER_PROFILE_TEST_CREDENTIAL"
    monkeypatch.setenv(env_name, credential)
    _store(_profile("existing-profile", api_key_env=env_name))
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps([_profile("new-profile", model=credential)]))
    with SessionLocal() as db:
        with pytest.raises(ValueError):
            seed_profiles(db, path)
        assert db.get(ModelProfile, "new-profile") is None


def test_no_query_verify_preserves_native_only_contract(signed_in, monkeypatch):
    from app.api import platform
    from app.services import native_model

    _flags(monkeypatch)
    assert signed_in.post("/api/models/verify").status_code == 409
    monkeypatch.setattr(platform, "settings", replace(platform.settings, ai_provider="native"))
    recorded = {"status": "loaded", "configured": True, "capability_evaluated": False,
                "checkpoint_sha256": "a" * 64}
    monkeypatch.setattr(native_model, "verify_native", lambda: recorded)
    response = signed_in.post("/api/models/verify")
    assert response.status_code == 200 and response.json() == recorded

    def unavailable():
        raise ValueError("The native checkpoint is corrupt or incompatible with this model runtime.")

    monkeypatch.setattr(native_model, "verify_native", unavailable)
    response = signed_in.post("/api/models/verify")
    assert response.status_code == 503
    assert "corrupt or incompatible" in response.json()["detail"]


def test_model_catalog_reads_never_load_native_weights(signed_in, monkeypatch):
    from app.services import ai, native_model

    _flags(monkeypatch)
    monkeypatch.setattr(ai, "settings", replace(ai.settings, ai_provider="native"))
    monkeypatch.setattr(native_model, "native_status", lambda: {
        "status": "not_loaded", "configured": True, "capability_evaluated": False,
    })

    def forbidden():
        raise AssertionError("Catalog reads must not load a checkpoint")

    monkeypatch.setattr(native_model, "verify_native", forbidden)
    response = signed_in.get("/api/models")
    assert response.status_code == 200
    assert response.json()["provider"] == "native"
    assert response.json()["native"]["capability_evaluated"] is False


@pytest.mark.parametrize("changes", [
    {"id": "../profile"}, {"provider": "unknown"}, {"tier": "unrestricted"},
    {"base_url": "https://operator@fixture.invalid/v1"},
    {"base_url": "https://fixture.invalid/v1?api_key=not-a-credential"},
    {"base_url": "https://fixture.invalid/v1#fragment"}, {"base_url": "file:///tmp/provider"},
    {"api_key_env": "invalid-variable-name"}, {"api_key": "unexpected-field"},
    {"context_window": True}, {"context_window": 0}, {"context_window": 2_000_001},
    {"max_output_tokens": 8192}, {"max_output_tokens": -1},
    {"input_price_per_million": "NaN"}, {"output_price_per_million": "Infinity"},
    {"input_price_per_million": "-0.1"}, {"output_price_per_million": "1000001"},
    {"enabled": "true"}, {"supports_tools": 1}, {"supports_streaming": None}, {"model": ""},
])
def test_profile_configuration_rejects_unsafe_or_ambiguous_fields(changes):
    with pytest.raises(ValueError):
        validate_profile(_profile("profile", **changes))


def test_seed_validates_entire_configuration_before_writing(signed_in, tmp_path):
    config = tmp_path / "profiles.json"
    config.write_text(json.dumps([_profile("new-valid"), _profile("invalid", provider="unknown")]))
    with SessionLocal() as db:
        with pytest.raises(ValueError):
            seed_profiles(db, config)
        assert db.get(ModelProfile, "new-valid") is None
    config.write_text(json.dumps([_profile("new-valid", enabled=False)]))
    with SessionLocal() as db:
        assert seed_profiles(db, config) == 1
        assert db.get(ModelProfile, "new-valid").enabled is False
        assert seed_profiles(db, config) == 1
        assert db.get(ModelProfile, "new-valid").api_key_env == ""
