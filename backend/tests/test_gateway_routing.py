"""Exercise routing and fail-closed gateway behavior with deterministic adapters."""
from __future__ import annotations

import asyncio
import json
import secrets
from dataclasses import replace
from decimal import Decimal

import pytest
from sqlalchemy import select

from app.db import SessionLocal
from app.gateway import profiles, service
from app.gateway.models import ModelProfile, UsageEntry, UserModelAllowance
from app.gateway.service import CircuitBreaker, Gateway, estimate_input_tokens
from app.gateway.types import GatewayEvent, GatewayRequest, ProviderError


class ScriptedAdapter:
    def __init__(self, scripts=None):
        self.scripts = scripts or {}
        self.calls = []
        self.requests = []

    async def stream(self, profile, request):
        self.calls.append(profile.id)
        self.requests.append(request)
        script = self.scripts.get(profile.id, [
            GatewayEvent("text_delta", {"text": f"Answer from {profile.id}"}),
            GatewayEvent("usage", {"input_tokens": 4, "output_tokens": 3}),
            GatewayEvent("stop", {"reason": "end_turn"}),
        ])
        for action in script:
            if isinstance(action, BaseException):
                raise action
            yield action


@pytest.fixture
def environment(signed_in, monkeypatch):
    for module in (service, profiles):
        monkeypatch.setattr(module, "settings", replace(module.settings,
            agent_enabled=True, frontier_enabled=True, agent_daily_tokens=100_000,
            agent_daily_cost_usd="10", agent_global_daily_tokens=1_000_000,
            agent_global_daily_cost_usd="100"))
    user_id = signed_in.get("/api/auth/me").json()["id"]
    with SessionLocal() as db:
        db.add(UserModelAllowance(user_id=user_id, max_tier="frontier", profile_ids=[],
            daily_tokens=100_000, daily_cost_usd=Decimal("10")))
        db.commit()
        yield db, user_id


def _add(db, profile_id, **changes):
    data = {
        "id": profile_id, "provider": "openai_compat", "base_url": "https://fixture.invalid/v1",
        "model": "fixture-model", "api_key_env": "", "context_window": 8192,
        "max_output_tokens": 128, "input_price_per_million": Decimal("0"),
        "output_price_per_million": Decimal("0"), "supports_tools": True,
        "supports_streaming": True, "tier": "cheap", "enabled": True, **changes,
    }
    row = ModelProfile(**data)
    db.add(row)
    db.commit()
    return row


def _request(**changes):
    return GatewayRequest(**{
        "messages": [{"role": "user", "content": "Return a short answer."}],
        "max_output_tokens": 16, **changes,
    })


def _complete(db, user_id, adapter, *, request=None, breaker=None, **kwargs):
    return asyncio.run(Gateway(db, adapter=adapter, breaker=breaker or CircuitBreaker())
                       .complete(user_id, "routing-test-run", request or _request(), **kwargs))


def _entries(db, user_id):
    return list(db.scalars(select(UsageEntry).where(UsageEntry.user_id == user_id)
                          .order_by(UsageEntry.created_at, UsageEntry.id)))


@pytest.mark.parametrize("task,tier", [
    ("chat", "cheap"), ("summary", "cheap"), ("code", "standard"),
    ("planning", "frontier"), ("verification", "frontier"),
])
def test_task_policy_selects_allowed_tier(environment, task, tier):
    db, user_id = environment
    for name in ("cheap", "standard", "frontier"):
        _add(db, name, tier=name)
    adapter = ScriptedAdapter()
    result = _complete(db, user_id, adapter, task_type=task)
    assert adapter.calls == [tier]
    assert result["profile_id"] == tier and result["text"] == f"Answer from {tier}"
    assert result["stop_reason"] == "end_turn" and "error" not in result
    entries = _entries(db, user_id)
    assert len(entries) == 1 and entries[0].outcome == "succeeded"
    assert entries[0].input_tokens == 4 and entries[0].output_tokens == 3
    assert entries[0].run_id == "routing-test-run"


def test_run_override_and_owner_preference_remain_within_allowance(environment):
    db, user_id = environment
    _add(db, "cheap")
    _add(db, "standard", tier="standard")
    _add(db, "frontier", tier="frontier")
    allowance = db.get(UserModelAllowance, user_id)
    allowance.max_tier = "standard"
    allowance.profile_ids = ["cheap", "standard"]
    allowance.preferred_profile_id = "standard"
    db.commit()
    preferred = ScriptedAdapter()
    assert _complete(db, user_id, preferred)["profile_id"] == "standard"
    assert preferred.calls == ["standard"]
    selected = ScriptedAdapter()
    assert _complete(db, user_id, selected, profile_id="cheap")["profile_id"] == "cheap"
    assert selected.calls == ["cheap"]
    for selection in ({"profile_id": "frontier"}, {"tier": "frontier"},
                      {"profile_id": "standard", "tier": "cheap"}):
        denied = ScriptedAdapter()
        result = _complete(db, user_id, denied, **selection)
        assert result["error"]["code"] == "profile_unavailable"
        assert denied.calls == []


def test_default_off_and_frontier_switch_cannot_be_bypassed(environment, monkeypatch):
    db, user_id = environment
    _add(db, "frontier", tier="frontier")
    monkeypatch.setattr(service, "settings", replace(service.settings, agent_enabled=False))
    adapter = ScriptedAdapter()
    result = _complete(db, user_id, adapter, profile_id="frontier")
    assert result["error"]["code"] == "agent_disabled"
    assert adapter.calls == [] and _entries(db, user_id) == []
    monkeypatch.setattr(service, "settings", replace(service.settings, agent_enabled=True, frontier_enabled=False))
    for kwargs in ({"profile_id": "frontier"}, {"tier": "frontier"}):
        assert _complete(db, user_id, adapter, **kwargs)["error"]["code"] == "profile_unavailable"
    assert adapter.calls == []


def test_router_excludes_disabled_tool_incapable_and_insufficient_context_profiles(environment):
    db, user_id = environment
    _add(db, "a-disabled", enabled=False)
    _add(db, "b-no-tools", supports_tools=False)
    _add(db, "c-too-small", context_window=512)
    _add(db, "d-output-too-small", max_output_tokens=8)
    _add(db, "e-usable")
    request = _request(messages=[{"role": "user", "content": "Inspect the evidence. " * 30}], tools=[{
        "type": "function", "function": {
            "name": "evidence_search", "description": "Search stored evidence",
            "parameters": {"type": "object", "properties": {}},
        },
    }])
    adapter = ScriptedAdapter()
    result = _complete(db, user_id, adapter, request=request)
    assert result["profile_id"] == "e-usable"
    assert adapter.calls == ["e-usable"]


@pytest.mark.parametrize("code,status", [
    ("provider_timeout", None), ("provider_rate_limited", 429), ("provider_unavailable", 503),
])
def test_retryable_failure_falls_back_with_backoff_and_attempt_ledger(environment, code, status):
    db, user_id = environment
    _add(db, "a-primary", tier="standard")
    _add(db, "b-fallback")
    adapter = ScriptedAdapter({"a-primary": [ProviderError(code, retryable=True, status_code=status)]})
    waits = []

    async def sleep(delay):
        waits.append(delay)

    gateway = Gateway(db, adapter=adapter, sleep=sleep, breaker=CircuitBreaker())
    result = asyncio.run(gateway.complete(user_id, "retry-run", _request(), task_type="code"))
    assert result["profile_id"] == "b-fallback" and "error" not in result
    assert adapter.calls == ["a-primary", "b-fallback"]
    assert len(waits) == 1 and 0 < waits[0] <= 2
    entries = _entries(db, user_id)
    assert [row.profile_id for row in entries] == ["a-primary", "b-fallback"]
    assert entries[0].outcome == code and entries[1].outcome == "succeeded"
    assert len(result["usage"]) == 2


def test_fallback_never_escalates_above_requested_tier(environment):
    db, user_id = environment
    _add(db, "cheap")
    _add(db, "standard", tier="standard")
    _add(db, "frontier", tier="frontier")
    adapter = ScriptedAdapter({"cheap": [ProviderError("provider_timeout", retryable=True)]})
    result = _complete(db, user_id, adapter, task_type="chat")
    assert result["error"]["code"] == "provider_timeout"
    assert adapter.calls == ["cheap"]


def test_nonretryable_failure_does_not_fall_back(environment):
    db, user_id = environment
    _add(db, "a-primary")
    _add(db, "b-fallback")
    adapter = ScriptedAdapter({"a-primary": [ProviderError("provider_http_error", retryable=False, status_code=401)]})
    result = _complete(db, user_id, adapter)
    assert result["error"]["code"] == "provider_http_error"
    assert adapter.calls == ["a-primary"]
    assert len(_entries(db, user_id)) == 1


def test_normalized_error_event_uses_the_same_retry_policy(environment):
    db, user_id = environment
    _add(db, "a-primary")
    _add(db, "b-fallback")
    adapter = ScriptedAdapter({"a-primary": [GatewayEvent("error", {
        "code": "provider_rate_limited", "retryable": True,
    })]})
    result = _complete(db, user_id, adapter)
    assert result["profile_id"] == "b-fallback" and "error" not in result
    assert adapter.calls == ["a-primary", "b-fallback"]


@pytest.mark.parametrize("partial", [
    GatewayEvent("text_delta", {"text": "A useful partial result."}),
    GatewayEvent("tool_call", {"id": "call-1", "name": "evidence_search", "arguments": {"query": "sample"}}),
])
def test_partial_text_or_tool_call_prevents_silent_provider_replacement(environment, partial):
    db, user_id = environment
    _add(db, "a-primary")
    _add(db, "b-fallback")
    adapter = ScriptedAdapter({"a-primary": [partial, ProviderError("provider_timeout", retryable=True)]})
    result = _complete(db, user_id, adapter)
    assert adapter.calls == ["a-primary"]
    assert result["error"]["code"] == "provider_timeout"
    assert result["stop_reason"] is None
    if partial.type == "text_delta":
        assert result["text"] == partial.data["text"]
    else:
        assert result["tool_calls"][0]["id"] == "call-1"
    assert len(_entries(db, user_id)) == 1


def test_breaker_opens_recovers_and_isolated_profiles_still_work():
    now = [100.0]
    breaker = CircuitBreaker(threshold=2, cooldown_seconds=30, clock=lambda: now[0])
    assert breaker.available("a")
    breaker.failure("a")
    assert breaker.available("a")
    breaker.failure("a")
    assert not breaker.available("a") and breaker.available("b")
    now[0] += 29.99
    assert not breaker.available("a")
    now[0] += 0.01
    assert breaker.available("a")
    breaker.success("a")
    breaker.failure("a")
    assert breaker.available("a")


def test_open_breaker_skips_provider_without_call_or_ledger_entry(environment):
    db, user_id = environment
    _add(db, "a-primary")
    _add(db, "b-fallback")
    breaker = CircuitBreaker(threshold=1, cooldown_seconds=30)
    breaker.failure("a-primary")
    adapter = ScriptedAdapter()
    result = _complete(db, user_id, adapter, breaker=breaker)
    assert result["profile_id"] == "b-fallback"
    assert adapter.calls == ["b-fallback"]
    assert [row.profile_id for row in _entries(db, user_id)] == ["b-fallback"]


@pytest.mark.parametrize("scope,resource", [
    ("run", "tokens"), ("user", "tokens"), ("global", "tokens"),
    ("run", "cost"), ("user", "cost"), ("global", "cost"),
])
def test_each_budget_scope_stops_before_provider_invocation(environment, monkeypatch, scope, resource):
    db, user_id = environment
    _add(db, "profile", input_price_per_million=Decimal("10"), output_price_per_million=Decimal("10"))
    kwargs = {}
    if scope == "run":
        kwargs = {"run_token_limit": 1} if resource == "tokens" else {"run_cost_limit": Decimal("0")}
    elif scope == "user":
        allowance = db.get(UserModelAllowance, user_id)
        if resource == "tokens":
            allowance.daily_tokens = 1
        else:
            allowance.daily_cost_usd = Decimal("0")
        db.commit()
    else:
        change = {"agent_global_daily_tokens": 1} if resource == "tokens" else {"agent_global_daily_cost_usd": "0"}
        monkeypatch.setattr(service, "settings", replace(service.settings, **change))
    adapter = ScriptedAdapter()
    result = _complete(db, user_id, adapter, **kwargs)
    assert result["error"]["code"] == "budget_exhausted"
    assert adapter.calls == [] and result["text"] == ""


def test_fallback_must_reserve_again_and_cannot_bypass_run_budget(environment):
    db, user_id = environment
    _add(db, "a-primary")
    _add(db, "b-fallback")
    request = _request()
    adapter = ScriptedAdapter({"a-primary": [ProviderError("provider_timeout", retryable=True)]})
    result = _complete(db, user_id, adapter, request=request,
                       run_token_limit=estimate_input_tokens(request) + request.max_output_tokens)
    assert result["error"]["code"] == "budget_exhausted"
    assert adapter.calls == ["a-primary"]
    entries = _entries(db, user_id)
    assert len(entries) == 2 and entries[0].outcome == "provider_timeout"
    assert entries[0].accounting_quality == "conservative"
    assert entries[1].outcome == "budget_exhausted"
    assert entries[1].accounting_quality == "not_called"
    assert entries[1].input_tokens == 0 and entries[1].output_tokens == 0


def test_incomplete_stream_cannot_claim_success(environment):
    db, user_id = environment
    _add(db, "profile")
    adapter = ScriptedAdapter({"profile": [GatewayEvent("text_delta", {"text": "Partial"})]})
    result = _complete(db, user_id, adapter)
    assert result["text"] == "Partial"
    assert result["stop_reason"] is None
    assert result["error"]["code"] == "incomplete_provider_stream"
    assert _entries(db, user_id)[0].outcome == "incomplete_provider_stream"


def test_incomplete_provider_stop_reason_is_not_rewritten_as_normal_completion(environment):
    db, user_id = environment
    _add(db, "profile")
    adapter = ScriptedAdapter({"profile": [
        GatewayEvent("text_delta", {"text": "Work remains."}),
        GatewayEvent("usage", {"input_tokens": 4, "output_tokens": 3}),
        GatewayEvent("stop", {"reason": "incomplete"}),
    ]})
    result = _complete(db, user_id, adapter)
    assert result["stop_reason"] == "incomplete"
    assert result["text"] == "Work remains."
    assert adapter.calls == ["profile"]


def test_responses_opaque_continuation_survives_internal_completion_and_stream(environment):
    db, user_id = environment
    _add(db, "responses-profile", provider="openai_responses")
    state = {
        "provider": "openai_responses", "model": "fixture-model", "output": [
            {"type": "reasoning", "id": "rs_fixture", "encrypted_content": "opaque-fixture-data", "summary": []},
            {"type": "function_call", "id": "fc_fixture", "call_id": "call-1",
             "name": "evidence_search", "arguments": '{"query":"sample"}'},
        ],
    }
    adapter = ScriptedAdapter({"responses-profile": [
        GatewayEvent("tool_call", {"id": "call-1", "name": "evidence_search", "arguments": {"query": "sample"}}),
        GatewayEvent("usage", {"input_tokens": 4, "output_tokens": 3}),
        GatewayEvent("stop", {"reason": "tool_calls", "provider_state": state}),
    ]})
    result = _complete(db, user_id, adapter)
    assert "error" not in result and result["stop_reason"] == "tool_calls"
    assert result["provider_state"] == state
    assert result["text"] == ""
    assert all("opaque-fixture-data" not in str(row.__dict__) for row in _entries(db, user_id))

    async def stream_again():
        gateway = Gateway(db, adapter=adapter, breaker=CircuitBreaker())
        return [event async for event in gateway.stream(user_id, "continuation-run", _request())]

    events = asyncio.run(stream_again())
    assert next(event.data["provider_state"] for event in events if event.type == "stop") == state
    assert all("opaque-fixture-data" not in json.dumps(event.data)
               for event in events if event.type != "stop")


def test_known_credentials_are_redacted_before_model_and_storage(environment, monkeypatch, caplog):
    db, user_id = environment
    env_name = "MEDHA_GATEWAY_ROUTING_TEST_CREDENTIAL"
    credential = secrets.token_urlsafe(32)
    monkeypatch.setenv(env_name, credential)
    _add(db, "profile", api_key_env=env_name)
    adapter = ScriptedAdapter({"profile": [
        GatewayEvent("text_delta", {"text": "Partial " + credential}),
        GatewayEvent("tool_call", {"id": "call", "name": "memory_write", "arguments": {"text": credential}}),
        RuntimeError("Transport exception contains " + credential),
    ]})
    result = _complete(db, user_id, adapter, request=_request(messages=[{
        "role": "user", "content": "Do not retain this value: " + credential,
    }]))
    assert result["error"]["code"] == "provider_error"
    assert "[REDACTED]" in result["text"]
    assert credential not in json.dumps(adapter.requests[0].messages)
    assert credential not in json.dumps(result) + caplog.text
    assert all(credential not in str(row.__dict__) for row in _entries(db, user_id))


def test_other_profile_credential_is_removed_from_schema_and_tool_result_keys(environment, monkeypatch):
    db, user_id = environment
    credential = secrets.token_urlsafe(32)
    env_name = "MEDHA_OTHER_PROFILE_ROUTING_CREDENTIAL"
    monkeypatch.setenv(env_name, credential)
    _add(db, "active-profile")
    _add(db, "other-profile", enabled=False, api_key_env=env_name)
    request = _request(tools=[{"type": "function", "function": {
        "name": "memory_write", "description": "Store a note",
        "parameters": {"type": "object", "properties": {credential: {"type": "string"}}},
    }}])
    adapter = ScriptedAdapter({"active-profile": [
        GatewayEvent("tool_call", {"id": "call", "name": "memory_write", "arguments": {credential: "note"}}),
        GatewayEvent("usage", {"input_tokens": 4, "output_tokens": 3}),
        GatewayEvent("stop", {"reason": "tool_calls"}),
    ]})
    result = _complete(db, user_id, adapter, request=request)
    assert "error" not in result
    assert credential not in json.dumps(adapter.requests[0].tools)
    assert credential not in json.dumps(result)
    assert "[REDACTED]" in result["tool_calls"][0]["arguments"]


@pytest.mark.parametrize("event_type", ["error", "stop"])
def test_untrusted_terminal_metadata_cannot_expose_provider_text(environment, monkeypatch, caplog, event_type):
    db, user_id = environment
    credential = secrets.token_urlsafe(32)
    monkeypatch.setenv("MEDHA_GATEWAY_METADATA_CREDENTIAL", credential)
    _add(db, "profile", api_key_env="MEDHA_GATEWAY_METADATA_CREDENTIAL")
    payload = {"code": credential, "reason": credential, "detail": credential}
    adapter = ScriptedAdapter({"profile": [GatewayEvent(event_type, payload)]})
    result = _complete(db, user_id, adapter)
    assert credential not in json.dumps(result) + caplog.text
    assert all(credential not in str(row.__dict__) for row in _entries(db, user_id))
    if event_type == "error":
        assert result["error"]["code"] == "provider_error"
    else:
        assert result["stop_reason"] == "stop"


def test_provider_output_limit_retains_partial_text_without_fallback(environment, monkeypatch):
    db, user_id = environment
    _add(db, "a-primary")
    _add(db, "b-fallback")
    monkeypatch.setattr(service, "settings", replace(service.settings, max_response_chars=64))
    adapter = ScriptedAdapter({"a-primary": [
        GatewayEvent("text_delta", {"text": "Partial"}),
        GatewayEvent("text_delta", {"text": "x" * 100}),
        GatewayEvent("stop", {"reason": "end_turn"}),
    ]})
    result = _complete(db, user_id, adapter)
    assert result["error"]["code"] == "output_limit_exceeded"
    assert result["text"] == "Partial" and result["stop_reason"] is None
    assert adapter.calls == ["a-primary"]


@pytest.mark.parametrize("selection,expected", [
    ({"task_type": "unknown"}, "invalid_routing_policy"),
    ({"tier": "unlimited"}, "invalid_routing_policy"),
    ({"profile_id": "missing"}, "profile_unavailable"),
])
def test_invalid_or_missing_route_is_a_safe_error_without_provider_call(environment, selection, expected):
    db, user_id = environment
    adapter = ScriptedAdapter()
    result = _complete(db, user_id, adapter, **selection)
    assert result["error"]["code"] == expected
    assert adapter.calls == []


def test_no_eligible_profile_does_not_make_a_provider_call(environment):
    db, user_id = environment
    _add(db, "disabled", enabled=False)
    adapter = ScriptedAdapter()
    result = _complete(db, user_id, adapter)
    assert result["error"]["code"] == "no_eligible_profile"
    assert adapter.calls == []
