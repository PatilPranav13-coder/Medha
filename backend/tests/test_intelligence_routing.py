"""Offline model selection against the real policy, counters and capability report format."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Sequence
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.factory import planning
from app.gateway import profiles, service
from app.gateway.accounting import reserve_call, settle_call
from app.gateway.models import BudgetCounter, ModelProfile, UsageEntry, UserModelAllowance
from app.gateway.types import GatewayRequest
from app.intelligence.contracts import Options
from app.intelligence.planning import select_plan
from app.intelligence.routing import RouteUnavailable, capability_registry, select_profile
from app.intelligence.understanding import classify
from app.models import Base, User
from app.services import native_model
from backend.medha_brain import GenerationParams, Message, StubBrain
from evals.capability import runner


@pytest.fixture
def db(monkeypatch: pytest.MonkeyPatch) -> Iterator[Session]:
    for module in (profiles, service):
        monkeypatch.setattr(module, "settings", replace(
            module.settings, agent_enabled=True, frontier_enabled=False, agent_daily_tokens=100_000,
            agent_daily_cost_usd="10", agent_global_daily_tokens=200_000, agent_global_daily_cost_usd="20",
        ))
    monkeypatch.setattr(service, "DEFAULT_BREAKER", service.CircuitBreaker(threshold=1))
    for key in ("MEDHA_INTELLIGENCE_BENCHMARKS", "MEDHA_FACTORY_AUTO_PROFILES", "FIXTURE_KEY"):
        monkeypatch.delenv(key, raising=False)
    engine = create_engine("sqlite://")
    tables = (User, ModelProfile, UserModelAllowance, BudgetCounter, UsageEntry)
    Base.metadata.create_all(engine, tables=[model.__table__ for model in tables])
    with Session(engine, expire_on_commit=False) as session:
        session.add(User(id="owner", email="owner@example.invalid", password_hash="unusable"))
        session.commit()
        yield session
    engine.dispose()


def add(db: Session, name: str, **changes) -> ModelProfile:
    profile = ModelProfile(**{
        "id": name, "provider": "openai_compat", "base_url": "https://fixture.invalid/v1",
        "model": name, "tier": "standard", "enabled": True, **changes,
    })
    db.add(profile)
    db.commit()
    return profile


def choose(db: Session, task: str = "code", **kwargs) -> str:
    return select_profile(db, "owner", task, 100, 50, **kwargs).id


def denied(db: Session, reason: str, **kwargs) -> None:
    with pytest.raises(RouteUnavailable) as caught:
        choose(db, **kwargs)
    assert caught.value.code == str(caught.value) == reason


def test_no_data_falls_back_only_within_permitted_task_tiers(db: Session, monkeypatch: pytest.MonkeyPatch):
    denied(db, "no_eligible_profile")
    add(db, "expensive", input_price_per_million=Decimal("1"))
    add(db, "standard")
    denied(db, "no_eligible_profile", task="chat")
    add(db, "low", tier="cheap")
    assert choose(db, "chat") == "low"
    assert choose(db) == "standard"
    assert all(entry.scores == {} for entry in capability_registry(db, "owner"))
    monkeypatch.setattr(service, "settings", replace(service.settings, agent_enabled=False))
    denied(db, "agent_disabled", profile_id="standard")
    assert not list(db.scalars(select(UsageEntry)))


def test_registry_cannot_disclose_or_choose_another_owners_profiles(db: Session):
    add(db, "allowed")
    add(db, "other")
    add(db, "disabled", enabled=False)
    add(db, "frontier", tier="frontier")
    allowance = UserModelAllowance(
        user_id="owner", max_tier="frontier", preferred_profile_id="other",
        profile_ids=["allowed", "disabled", "frontier"], daily_tokens=5000, daily_cost_usd=1,
    )
    db.add(allowance)
    db.commit()
    assert [entry.profile.id for entry in capability_registry(db, "owner")] == ["allowed"]
    denied(db, "profile_unavailable")
    for name in ("disabled", "other", "unknown", "frontier"):
        denied(db, "profile_unavailable", profile_id=name, task="planning")
    assert choose(db, profile_id="allowed") == "allowed"
    allowance.max_tier = "cheap"
    db.commit()
    denied(db, "profile_unavailable", profile_id="allowed")


def test_factory_keeps_its_automatic_selection_policy(db: Session, monkeypatch: pytest.MonkeyPatch):
    add(db, "external")
    denied(db, "no_eligible_profile", factory=True)
    add(db, "local", base_url="http://localhost:9000")
    assert choose(db, factory=True) == "local"
    monkeypatch.setenv("MEDHA_FACTORY_AUTO_PROFILES", "external")
    assert choose(db, factory=True) == "external"


def test_factory_schema_is_sized_before_ranking_and_can_fall_back(db: Session, monkeypatch: pytest.MonkeyPatch):
    prompt = "Build a full-stack website."
    options = Options(project_id="project")
    messages = planning.planning_messages({"description": prompt, "platforms": options.platforms, "revision": 1})
    schema_size = service.estimate_input_tokens(GatewayRequest(messages, response_schema=planning.response_schema()))
    monkeypatch.setenv("MEDHA_FACTORY_AUTO_PROFILES", "preferred,backup")
    monkeypatch.setenv("MEDHA_FACTORY_SCHEMA_PROFILES", "")
    add(db, "preferred", context_window=schema_size + 256)
    add(db, "backup", tier="cheap")
    assert select_plan(db, "owner", classify(prompt), options, prompt, safety=False).model_profile == "preferred"
    monkeypatch.setenv("MEDHA_FACTORY_SCHEMA_PROFILES", "preferred")
    assert select_plan(db, "owner", classify(prompt), options, prompt, safety=False).model_profile == "backup"


def test_factory_preflight_reserves_room_for_the_actual_planner_output(db: Session, monkeypatch: pytest.MonkeyPatch):
    prompt = "Build a full-stack website."
    options = Options(project_id="project")
    monkeypatch.setenv("MEDHA_FACTORY_SCHEMA_PROFILES", "")
    add(db, "large", base_url="http://localhost:9000", context_window=16384, max_output_tokens=8192)
    # A fresh default 32k run assigns 8k tokens to planning, including the prompt.
    monkeypatch.setattr(service, "settings", replace(service.settings, agent_global_daily_tokens=7999))
    plan = select_plan(db, "owner", classify(prompt), options, prompt, safety=False)
    assert plan.status == "blocked" and plan.reason == "budget_exhausted"
    monkeypatch.setattr(service, "settings", replace(service.settings, agent_global_daily_tokens=8000))
    assert select_plan(db, "owner", classify(prompt), options, prompt, safety=False).model_profile == "large"
    long_prompt = prompt + "x" * 8100
    plan = select_plan(db, "owner", classify(long_prompt), options, long_prompt, safety=False)
    assert plan.reason == "budget_exhausted"


def test_availability_tools_schema_and_exact_context_boundaries(db: Session, monkeypatch: pytest.MonkeyPatch):
    add(db, "missing", api_key_env="FIXTURE_KEY")
    denied(db, "no_eligible_profile")
    add(db, "text", supports_tools=False)
    denied(db, "tools_not_supported", require_tools=True)
    monkeypatch.setenv("FIXTURE_KEY", "fixture")
    add(db, "messages", provider="anthropic_messages", api_key_env="FIXTURE_KEY")
    denied(db, "profile_unavailable", profile_id="messages", require_schema=True)
    add(db, "limited", context_window=405)
    add(db, "short", max_output_tokens=49)
    for name in ("limited", "short"):
        denied(db, "context_limit", profile_id=name)
    service.DEFAULT_BREAKER.failure("missing")
    denied(db, "circuit_open", profile_id="missing")
    add(db, "fallback", tier="cheap", context_window=406, max_output_tokens=50)
    assert choose(db, require_tools=True, require_schema=True) == "fallback"


def test_missing_native_runtime_or_checkpoint_falls_back_without_loading_weights(db: Session, monkeypatch):
    add(db, "native", provider="medha_native", base_url="", supports_tools=False, supports_streaming=False)
    add(db, "backup", tier="cheap")
    monkeypatch.setattr(native_model, "native_status", lambda: {"configured": False})
    assert choose(db) == "backup"
    monkeypatch.setattr(native_model, "native_status", lambda: {"configured": True})
    assert choose(db) == "native"


def test_rejects_invalid_policy_before_model_lookup(db: Session):
    denied(db, "invalid_routing_policy", task="unregistered")
    denied(db, "invalid_routing_policy", require_tools="false")
    denied(db, "invalid_routing_policy", profile_id="")
    denied(db, "invalid_routing_policy", factory=True, schema_input_tokens=99)
    with pytest.raises(RouteUnavailable, match="invalid_routing_policy"):
        select_profile(db, "owner", "code", True, 25)


@pytest.mark.parametrize("scope", ["user", "global", "run"])
@pytest.mark.parametrize("kind", ["tokens", "cost"])
def test_preflight_counts_used_and_reserved_against_tightest_stored_cap(db: Session, scope: str, kind: str):
    add(db, "priced", input_price_per_million=Decimal("1"), output_price_per_million=Decimal("1"))
    # Two existing 10-token calls, one settled and one outstanding. The original
    # cap remains binding even after system/user limits are raised.
    token_limit = 169 if kind == "tokens" else 1000
    cost_limit = Decimal("0.00016999") if kind == "cost" else Decimal("1")
    for settled in (True, False):
        call = reserve_call(
            db, user_id="owner", run_id="run", profile_id="priced", task_type="code",
            input_tokens=5, max_output_tokens=5, input_price=Decimal("1"), output_price=Decimal("1"),
            run_token_limit=token_limit if scope == "run" else 1000,
            run_cost_limit=cost_limit if scope == "run" else Decimal("1"),
            user_day_tokens=token_limit if scope == "user" else 1000,
            user_day_cost=cost_limit if scope == "user" else Decimal("1"),
            global_day_tokens=token_limit if scope == "global" else 1000,
            global_day_cost=cost_limit if scope == "global" else Decimal("1"),
        )
        if settled:
            settle_call(db, call.id, input_tokens=5, output_tokens=5, latency_ms=1, outcome="succeeded",
                        input_price=Decimal("1"), output_price=Decimal("1"))
    denied(db, "budget_exhausted", run_id="run")
    assert select_profile(db, "owner", "code", 99, 50, run_id="run").id == "priced"
    assert len(list(db.scalars(select(UsageEntry)))) == 2


def test_zero_spend_and_invalid_global_configuration(db: Session, monkeypatch: pytest.MonkeyPatch):
    add(db, "paid", input_price_per_million=Decimal("0.00000001"))
    denied(db, "budget_exhausted", run_cost_limit=Decimal("0"))
    add(db, "free", tier="cheap")
    assert choose(db, run_cost_limit=Decimal("0")) == "free"
    denied(db, "budget_exhausted", run_token_limit=149)
    monkeypatch.setattr(service, "settings", replace(service.settings, agent_global_daily_tokens=149))
    denied(db, "budget_exhausted")
    monkeypatch.setattr(service, "settings", replace(service.settings, agent_global_daily_cost_usd="NaN"))
    denied(db, "invalid_budget_configuration")
    monkeypatch.setattr(service, "settings", replace(service.settings, agent_global_daily_cost_usd="10"))
    monkeypatch.setattr(profiles, "settings", replace(profiles.settings, agent_daily_cost_usd="invalid"))
    denied(db, "invalid_budget_configuration")
    assert not list(db.scalars(select(BudgetCounter)))


def test_cache_write_premium_is_reserved_in_preflight(db: Session, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FIXTURE_KEY", "fixture")
    add(db, "messages", provider="anthropic_messages", api_key_env="FIXTURE_KEY", input_price_per_million=1)
    assert choose(db, run_cost_limit=Decimal("0.0001")) == "messages"
    denied(db, "budget_exhausted", cache_prefix=True, run_cost_limit=Decimal("0.0001"))


def report_fixture(directory: Path, model: str, miss: str) -> dict:
    """Use the actual 210-task report writer with fake generation and offline checks."""
    conversations = {
        tuple(task["turns"]): task["expected"] for task in runner.load_tasks() if task["checker"] == "multi_turn"
    }

    class OfflineBrain(StubBrain):
        def generate_stream(self, messages: Sequence[Message], params: GenerationParams) -> Iterator[str]:
            history = tuple(m["content"] for m in messages if m["role"] == "user")
            yield conversations.get(history, "offline answer")

    def check(task, _generated):
        return task["id"] != miss, ""

    with patch.object(runner, "check_answer", check):
        report = runner.run_suite(OfflineBrain())
    report["provider"] = "openai_compat"
    runner.write_report(model, directory / model, report, release_gate=True)
    assert report["release_gate"]["passed"]
    return report


def configure(directory: Path, fingerprint: str, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = directory / "approved.json"
    pins = {p.parent.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.glob("*/metrics.json")}
    manifest.write_text(json.dumps({"benchmark_sha256": fingerprint, "profiles": pins}), encoding="utf-8")
    monkeypatch.setenv("MEDHA_INTELLIGENCE_BENCHMARKS", str(manifest))


def test_measured_task_ranking_after_permission_and_budget_filters(
    db: Session, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    add(db, "general")
    add(db, "specialist", tier="cheap", input_price_per_million=1)
    report_fixture(tmp_path, "general", "code-py-01")
    report = report_fixture(tmp_path, "specialist", "know-001")
    configure(tmp_path, report["benchmark_sha256"], monkeypatch)
    entries = capability_registry(db, "owner")
    assert entries[0].scores["coding"] == 39 / 40
    assert choose(db) == "specialist"
    assert choose(db, "research") == "general"
    assert choose(db, run_cost_limit=Decimal(0)) == "general"
    assert choose(db, profile_id="general") == "general"
    db.add(UserModelAllowance(user_id="owner", profile_ids=["general"], daily_tokens=1000))
    db.commit()
    assert choose(db) == "general"


def test_untrusted_modified_and_incomplete_evidence_cannot_change_ranking(
    db: Session, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    add(db, "fallback")
    add(db, "candidate", tier="cheap")
    report = report_fixture(tmp_path, "candidate", "know-001")
    metrics = tmp_path / "candidate" / "metrics.json"
    fingerprint = report["benchmark_sha256"]
    assert choose(db) == "fallback"  # No manifest, even when a report is present.
    configure(tmp_path, fingerprint, monkeypatch)
    assert choose(db) == "candidate"
    metrics.write_bytes(metrics.read_bytes() + b" ")
    assert choose(db) == "fallback"
    metrics.write_text('{"model":"replaced",' + json.dumps(report)[1:], encoding="utf-8")
    configure(tmp_path, fingerprint, monkeypatch)
    assert choose(db) == "fallback"
    first, *others = report["results"]
    for changes in (
        {"provider": "medha", "checkpoint_gate": {"passed": True, "failures": []}},
        {"provider": "stub"}, {"model": "other"}, {"benchmark_sha256": "0" * 64},
        {"release_gate": {"passed": False, "failures": []}}, {"results": others},
        {"results": [others[0], *others]}, {"results": [{**first, "passed": "false"}, *others]},
        {"results": [{**first, "error_type": "timeout"}, *others]},
        {"results": [{**first, "checker_note": "worker unavailable: offline"}, *others]},
        {"results": [{**first, "passed": True}, *others]}, {"categories": {"coding": {"rate": 1.0}}},
    ):
        metrics.write_text(json.dumps({**report, **changes}), encoding="utf-8")
        configure(tmp_path, fingerprint, monkeypatch)
        assert choose(db) == "fallback"
