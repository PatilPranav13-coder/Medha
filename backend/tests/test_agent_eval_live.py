"""Explicit real-mode boundaries using the actual ledger and fake transport only."""
from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from decimal import Decimal
from uuid import uuid4

import pytest
from app.gateway import profiles, service
from app.gateway.models import BudgetCounter, ModelProfile, UsageEntry, UserModelAllowance
from app.gateway.service import CircuitBreaker, Gateway, estimate_input_tokens
from app.gateway.types import GatewayEvent, GatewayRequest, ProviderError
from app.models import User
from sqlalchemy import func, select

from evals.agent import live
from evals.agent.live import LiveConfigurationError, LiveGatewayBridge

from .test_agent_queue import isolated_agent_database
from .test_gateway_routing import ScriptedAdapter

REQUEST = GatewayRequest([{"role": "user", "content": "Evaluate this owner-authorized fixture."}], max_output_tokens=16)
RESERVATION = estimate_input_tokens(REQUEST) + REQUEST.max_output_tokens
RESERVED_COST = Decimal(estimate_input_tokens(REQUEST) + REQUEST.max_output_tokens * 2) / Decimal(1_000_000)


@pytest.fixture
def database(tmp_path, monkeypatch):
    for module in (live, service, profiles):
        monkeypatch.setattr(module, "settings", replace(module.settings, agent_enabled=True,
            frontier_enabled=False, agent_daily_tokens=100_000, agent_daily_cost_usd="10",
            agent_global_daily_tokens=1_000_000, agent_global_daily_cost_usd="100"))
    with isolated_agent_database(tmp_path) as factory:
        with factory() as db:
            fixtures = (("primary", True), ("review", True), ("outside-allowance", True), ("disabled", False))
            db.add_all([ModelProfile(id=name, provider="openai_compat", base_url="https://fixture.invalid/v1",
                model=name, api_key_env="MEDHA_EVAL_FIXTURE_API_KEY", context_window=32768, max_output_tokens=128,
                input_price_per_million=Decimal(1), output_price_per_million=Decimal(2), tier="cheap", enabled=enabled)
                for name, enabled in fixtures])
            db.add(UserModelAllowance(user_id="owner-one", max_tier="standard", profile_ids=["primary", "review"],
                daily_tokens=100_000, daily_cost_usd=Decimal(10)))
            db.commit()
        yield factory


def bridge(factory, adapter=None, **options):
    adapter = adapter or ScriptedAdapter()
    values = {"allow_live": True, "max_tokens": 10_000, "max_cost_usd": Decimal(1),
              "suite_max_tokens": 20_000, "suite_max_cost_usd": Decimal(2), **options}
    owner_bridge = LiveGatewayBridge("owner-one", "primary", session_factory=factory,
        gateway_factory=lambda db: Gateway(db, adapter=adapter, breaker=CircuitBreaker(), sleep=no_wait), **values)
    return owner_bridge, adapter


async def no_wait(_seconds):
    return None


async def consume(bound, run_id="fixture-run", request=REQUEST, **policy):
    return [event async for event in bound.stream("different-fixture-owner", run_id, request, **policy)]


def invoke(owner_bridge, run_id="fixture-run", request=REQUEST, **policy):
    return asyncio.run(consume(owner_bridge.factory(None, object(), object()), run_id, request, **policy))


def errors(events):
    return [event.data["code"] for event in events if event.type == "error"]


def usage(factory):
    with factory() as db:
        return list(db.scalars(select(UsageEntry).order_by(UsageEntry.created_at, UsageEntry.id)))


@pytest.mark.parametrize("opt_in", [False, None, 1, "true"])
def test_live_transport_requires_literal_explicit_opt_in_before_database_access(opt_in):
    def forbidden():
        pytest.fail("Missing live opt-in must not inspect configuration or invoke inference.")

    with pytest.raises(LiveConfigurationError) as error:
        LiveGatewayBridge("owner-one", "primary", allow_live=opt_in, session_factory=forbidden)
    assert error.value.code == "live_opt_in_required"


def test_live_mode_still_requires_the_deployment_feature_flag(database, monkeypatch):
    monkeypatch.setattr(live, "settings", replace(live.settings, agent_enabled=False))
    with pytest.raises(LiveConfigurationError, match="agent_disabled"):
        bridge(database)


@pytest.mark.parametrize("changes", [
    {"max_tokens": 0}, {"max_tokens": True}, {"max_tokens": 1_000_001},
    {"suite_max_tokens": -1}, {"suite_max_tokens": 10**12 + 1},
    {"max_cost_usd": True}, {"max_cost_usd": Decimal("NaN")}, {"max_cost_usd": Decimal("Infinity")},
    {"max_cost_usd": Decimal(-1)}, {"max_cost_usd": Decimal(1001)},
    {"suite_max_cost_usd": Decimal(1_000_001)},
])
def test_invalid_live_budgets_fail_before_provider_access(database, changes):
    with pytest.raises(LiveConfigurationError, match="invalid_evaluation_budget"):
        bridge(database, **changes)
    assert usage(database) == []


def test_cap_rounding_never_increases_the_owners_declared_currency_limit(database):
    owner_bridge, _ = bridge(database, max_cost_usd=Decimal("0.000000019"))
    assert owner_bridge.max_cost_usd == Decimal("0.00000001")


@pytest.mark.parametrize("owner,profile,code", [
    ("missing-owner", "primary", "unknown_evaluation_owner"),
    ("owner-one", "missing-profile", "profile_unavailable"),
    ("owner-one", "outside-allowance", "profile_unavailable"),
    ("owner-one", "disabled", "profile_unavailable"),
])
def test_preflight_requires_existing_owner_and_current_profile_permission(database, owner, profile, code):
    with pytest.raises(LiveConfigurationError) as error:
        LiveGatewayBridge(owner, profile, allow_live=True, session_factory=database)
    assert error.value.code == code
    assert usage(database) == []


def test_fixture_database_script_and_owner_cannot_replace_real_inference_or_its_ledger(database, tmp_path):
    class ForbiddenScript:
        def __iter__(self):
            pytest.fail("Live mode must not consume a deterministic script.")

    other_path = tmp_path / "fixture"
    other_path.mkdir()
    owner_bridge, adapter = bridge(database)
    with isolated_agent_database(other_path) as fixture_factory:
        with fixture_factory() as fixture_db:
            bound = owner_bridge.factory(fixture_db, object(), ForbiddenScript())
            first = asyncio.run(consume(bound, "fixture-run-one"))
            second = asyncio.run(consume(bound, "fixture-run-one"))
            third = asyncio.run(consume(bound, "fixture-run-two"))
            assert fixture_db.scalar(select(func.count()).select_from(UsageEntry)) == 0
            assert fixture_db.scalar(select(func.count()).select_from(BudgetCounter)) == 0
    assert not errors(first + second + third)
    assert adapter.calls == ["primary", "primary", "primary"]
    entries = usage(database)
    assert {entry.user_id for entry in entries} == {"owner-one"}
    assert entries[0].run_id == entries[1].run_id != entries[2].run_id
    assert not {entry.run_id for entry in entries} & {"fixture-run-one", "fixture-run-two"}
    assert len(owner_bridge.usage_loader("fixture-run-one")) == 2
    assert len(owner_bridge.usage_loader("fixture-run-two")) == 1
    assert owner_bridge.usage_loader("unknown-fixture") == []
    assert owner_bridge.usage_loader("fixture-run-one")[0]["input_tokens"] == 4
    assert owner_bridge.usage_loader("fixture-run-one")[0]["output_tokens"] == 3


def test_permitted_review_override_is_honored_and_unpermitted_override_never_calls_provider(database):
    owner_bridge, adapter = bridge(database)
    assert not errors(invoke(owner_bridge, profile_id="review", tier="cheap", task_type="verification"))
    denied = invoke(owner_bridge, "another-run", profile_id="outside-allowance")
    assert errors(denied) == ["profile_unavailable"]
    assert adapter.calls == ["review"]
    assert usage(database)[0].profile_id == "review"


@pytest.mark.parametrize("revocation", ["profile", "allowance", "owner"])
def test_live_stream_rechecks_current_canonical_permissions_after_preflight(database, revocation):
    owner_bridge, adapter = bridge(database)
    with database() as db:
        if revocation == "profile":
            db.get(ModelProfile, "primary").enabled = False
        elif revocation == "allowance":
            db.get(UserModelAllowance, "owner-one").profile_ids = ["review"]
        else:
            db.delete(db.get(User, "owner-one"))
        db.commit()
    assert errors(invoke(owner_bridge)) == ["profile_unavailable"]
    assert adapter.calls == [] and usage(database) == []


@pytest.mark.parametrize("scope", ["run", "suite", "owner", "global"])
@pytest.mark.parametrize("resource", ["tokens", "cost"])
def test_each_canonical_or_evaluation_budget_stops_real_transport_at_its_boundary(
    database, monkeypatch, scope, resource,
):
    adapter = ScriptedAdapter({"primary": [GatewayEvent("text_delta", {"text": "Partial usage fixture."}),
                                          GatewayEvent("stop", {"reason": "stop"})]})
    options = {}
    if scope in {"run", "suite"}:
        prefix = "suite_" if scope == "suite" else ""
        options[prefix + ("max_tokens" if resource == "tokens" else "max_cost_usd")] = (
            RESERVATION if resource == "tokens" else RESERVED_COST)
    elif scope == "owner":
        with database() as db:
            allowance = db.get(UserModelAllowance, "owner-one")
            if resource == "tokens":
                allowance.daily_tokens = RESERVATION
            else:
                allowance.daily_cost_usd = RESERVED_COST
            db.commit()
    else:
        setting = {"agent_global_daily_tokens": RESERVATION} if resource == "tokens" else {
            "agent_global_daily_cost_usd": str(RESERVED_COST)}
        monkeypatch.setattr(service, "settings", replace(service.settings, **setting))
    owner_bridge, _ = bridge(database, adapter, **options)
    first = invoke(owner_bridge, "first-fixture")
    second = invoke(owner_bridge, "first-fixture" if scope == "run" else "fresh-fixture")
    assert not errors(first)
    assert errors(second) == ["budget_exhausted"]
    assert adapter.calls == ["primary"]
    entries = usage(database)
    assert [entry.outcome for entry in entries] == ["succeeded", "budget_exhausted"]
    assert entries[0].accounting_quality == "conservative"
    assert entries[0].input_tokens is None and entries[0].output_tokens is None
    assert entries[1].estimated_cost_usd == Decimal(0)


@pytest.mark.parametrize("source", ["operator", "task"])
def test_operator_and_task_caps_can_only_narrow_run_allowance(database, source):
    owner_bridge, adapter = bridge(database, **({"max_tokens": 1} if source == "operator" else {}))
    events = invoke(owner_bridge, run_token_limit=1_000_000 if source == "operator" else 1)
    assert errors(events) == ["budget_exhausted"]
    assert adapter.calls == []
    assert usage(database)[0].outcome == "budget_exhausted"


def test_retryable_provider_fallback_is_real_and_every_attempt_uses_the_canonical_ledger(database):
    adapter = ScriptedAdapter({"primary": [ProviderError("provider_timeout", retryable=True)]})
    owner_bridge, _ = bridge(database, adapter)
    events = invoke(owner_bridge)
    assert not errors(events) and adapter.calls == ["primary", "review"]
    assert next(event.data["profile_id"] for event in events if event.type == "stop") == "review"
    entries = usage(database)
    assert [entry.outcome for entry in entries] == ["provider_timeout", "succeeded"]
    assert len({entry.run_id for entry in entries}) == 1
    assert len(owner_bridge.usage_loader("fixture-run")) == 2


class BlockingAdapter:
    def __init__(self):
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.closed = False
        self.calls = 0

    async def stream(self, _profile, _request):
        self.calls += 1
        try:
            self.entered.set()
            yield GatewayEvent("text_delta", {"text": "A bounded partial result."})
            if self.calls == 1:
                await self.release.wait()
            yield GatewayEvent("stop", {"reason": "stop"})
        finally:
            self.closed = True


def test_concurrent_fixture_runs_cannot_reserve_the_same_remaining_suite_allowance(database):
    async def exercise():
        adapter = BlockingAdapter()
        owner_bridge, _ = bridge(database, adapter, suite_max_tokens=RESERVATION)
        bound = owner_bridge.factory(None, None, None)
        first = asyncio.create_task(consume(bound, "first"))
        await asyncio.wait_for(adapter.entered.wait(), 1)
        second = asyncio.create_task(consume(bound, "second"))
        await asyncio.sleep(0)
        assert adapter.calls == 1
        adapter.release.set()
        results = await asyncio.wait_for(asyncio.gather(first, second), 2)
        assert not errors(results[0]) and errors(results[1]) == ["budget_exhausted"]
        assert adapter.calls == 1

    asyncio.run(exercise())


def test_cancellation_settles_unknown_usage_and_releases_the_live_bridge_lock(database):
    async def exercise():
        adapter = BlockingAdapter()
        owner_bridge, _ = bridge(database, adapter)
        bound = owner_bridge.factory(None, None, None)
        task = asyncio.create_task(consume(bound))
        await asyncio.wait_for(adapter.entered.wait(), 1)
        assert usage(database)[0].outcome == "reserved"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert adapter.closed
        cancelled = usage(database)[0]
        assert cancelled.outcome == "cancelled" and cancelled.accounting_quality == "conservative"
        assert cancelled.input_tokens is None and cancelled.output_tokens is None
        with database() as db:
            counter = db.get(BudgetCounter, f"run:owner-one:{cancelled.run_id}")
            assert counter.reserved_tokens == 0 and counter.used_tokens == RESERVATION
        next_events = await asyncio.wait_for(consume(bound, "after-cancel"), 2)
        assert not errors(next_events)

    asyncio.run(exercise())


@pytest.mark.parametrize("run_id", [None, "", "x" * 37, 12])
def test_invalid_fixture_run_identifiers_cannot_create_a_provider_attempt(database, run_id):
    owner_bridge, adapter = bridge(database)
    assert errors(invoke(owner_bridge, run_id)) == ["live_evaluation_unavailable"]
    assert adapter.calls == [] and usage(database) == []


def test_credential_values_never_enter_profile_snapshots_prompt_output_ledger_or_logs(database, monkeypatch, caplog):
    secret = "fixture-credential-" + uuid4().hex
    monkeypatch.setenv("MEDHA_EVAL_FIXTURE_API_KEY", secret)
    adapter = ScriptedAdapter({"primary": [RuntimeError(secret)]})
    owner_bridge, _ = bridge(database, adapter)
    assert {row["id"] for row in owner_bridge.profile_rows} == {"primary", "review"}
    assert {row["api_key_env"] for row in owner_bridge.profile_rows} == {"MEDHA_EVAL_FIXTURE_API_KEY"}
    request = GatewayRequest([{"role": "user", "content": secret}], max_output_tokens=16)
    events = invoke(owner_bridge, request=request)
    assert errors(events) == ["provider_error"]
    material = json.dumps({"profiles": owner_bridge.profile_rows,
        "events": [event.data for event in events], "usage": owner_bridge.usage_loader("fixture-run"),
        "requests": [request.messages for request in adapter.requests]}, default=str)
    assert secret not in material and secret not in caplog.text


def test_credential_bearing_metadata_fails_closed_without_reprinting_it(database, monkeypatch):
    secret = "fixture-credential-" + uuid4().hex
    monkeypatch.setenv("MEDHA_EVAL_FIXTURE_API_KEY", secret)
    with database() as db:
        db.get(ModelProfile, "primary").model = secret
        db.commit()
    with pytest.raises(LiveConfigurationError) as error:
        bridge(database)
    assert error.value.code == "invalid_profile_metadata" and secret not in str(error.value)


def test_unexpected_configuration_stream_and_usage_failures_have_stable_redacted_codes(database):
    def broken():
        raise RuntimeError("A private database connection detail must not escape.")

    with pytest.raises(LiveConfigurationError, match="live_configuration_unavailable"):
        LiveGatewayBridge("owner-one", "primary", allow_live=True, session_factory=broken)
    owner_bridge, _ = bridge(database)
    invoke(owner_bridge)
    owner_bridge.session_factory = broken
    assert errors(invoke(owner_bridge, "later")) == ["live_evaluation_unavailable"]
    with pytest.raises(LiveConfigurationError, match="live_usage_unavailable"):
        owner_bridge.usage_loader("fixture-run")
