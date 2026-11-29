"""Budget controls use real SQLite transactions, including competing sessions."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from threading import Barrier

import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker

from app.gateway.accounting import BudgetExhausted, reserve_call, settle_call
from app.gateway.models import BudgetCounter, ModelProfile, UsageEntry
from app.models import Base, User

_NOW = datetime(2026, 11, 29, 12, tzinfo=timezone.utc)
_INPUT_PRICE = Decimal("1")
_OUTPUT_PRICE = Decimal("2")
_RESERVED_COST = Decimal("0.00001600")


@pytest.fixture
def database(tmp_path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'accounting.db'}",
        connect_args={"check_same_thread": False, "timeout": 15},
    )

    @event.listens_for(engine, "connect")
    def foreign_keys(connection, _record):
        connection.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    factory = sessionmaker(engine, expire_on_commit=False)
    with factory() as db:
        db.add_all([
            User(id="owner-one", email="owner-one@example.invalid", password_hash="unusable-test-hash"),
            User(id="owner-two", email="owner-two@example.invalid", password_hash="unusable-test-hash"),
            ModelProfile(id="fixture", provider="openai_compat", base_url="https://provider.invalid", model="fixture"),
        ])
        db.commit()
    yield factory
    engine.dispose()


def reserve(db, **changes):
    arguments = dict(
        user_id="owner-one", run_id="run-one", profile_id="fixture", task_type="planning",
        input_tokens=4, max_output_tokens=6, input_price=_INPUT_PRICE, output_price=_OUTPUT_PRICE,
        run_token_limit=1000, run_cost_limit=Decimal("1"),
        user_day_tokens=10_000, user_day_cost=Decimal("10"),
        global_day_tokens=100_000, global_day_cost=Decimal("100"), now=_NOW,
    )
    arguments.update(changes)
    return reserve_call(db, **arguments)


def settle(db, entry_id, **changes):
    arguments = dict(input_tokens=2, output_tokens=3, latency_ms=12, outcome="succeeded",
                     input_price=_INPUT_PRICE, output_price=_OUTPUT_PRICE)
    arguments.update(changes)
    return settle_call(db, entry_id, **arguments)


def counters(db):
    return db.scalars(select(BudgetCounter).execution_options(populate_existing=True)).all()


@pytest.mark.parametrize("limit_name,value,scope", [
    ("run_token_limit", 9, "run"),
    ("user_day_tokens", 9, "user_day"),
    ("global_day_tokens", 9, "global_day"),
    ("run_cost_limit", Decimal("0.000015"), "run"),
    ("user_day_cost", Decimal("0.000015"), "user_day"),
    ("global_day_cost", Decimal("0.000015"), "global_day"),
])
def test_every_scope_enforces_token_and_cost_caps(database, limit_name, value, scope):
    with database() as db:
        with pytest.raises(BudgetExhausted) as caught:
            reserve(db, **{limit_name: value})
        assert caught.value.code == "budget_exhausted"
        assert caught.value.scope == scope
        assert "owner" not in str(caught.value)
        entries = db.scalars(select(UsageEntry)).all()
        assert len(entries) == 1
        assert entries[0].outcome == "budget_exhausted"
        assert entries[0].input_tokens == entries[0].output_tokens == entries[0].reserved_tokens == 0
        assert entries[0].estimated_cost_usd == entries[0].reserved_cost_usd == 0
        assert entries[0].completed_at is not None
        assert entries[0].budget_keys == []
        assert all(counter.used_tokens == counter.reserved_tokens == 0 for counter in counters(db))
        assert all(counter.used_cost_usd == counter.reserved_cost_usd == 0 for counter in counters(db))


def test_reservation_is_durable_before_the_provider_is_called(database):
    with database() as first:
        entry = reserve(first)
    # Another worker can see the reservation before any provider work occurs.
    with database() as second:
        assert second.get(UsageEntry, entry.id).outcome == "reserved"
        values = counters(second)
        assert len(values) == 3
        assert all(counter.reserved_tokens == 10 and counter.used_tokens == 0 for counter in values)
        assert all(counter.reserved_cost_usd == _RESERVED_COST for counter in values)


def test_exact_settlement_releases_unused_budget_and_ledger_totals_match(database):
    with database() as db:
        first = settle(db, reserve(db).id)
        second = settle(db, reserve(db).id, input_tokens=1, output_tokens=2)
        assert (first.input_tokens, first.output_tokens, first.accounting_quality) == (2, 3, "reported")
        assert first.estimated_cost_usd == Decimal("0.00000800")
        assert second.estimated_cost_usd == Decimal("0.00000500")
        assert first.completed_at is not None
        entries = db.scalars(select(UsageEntry)).all()
        total_tokens = sum(entry.input_tokens + entry.output_tokens for entry in entries)
        total_cost = sum(entry.estimated_cost_usd for entry in entries)
        for counter in counters(db):
            assert counter.used_tokens == total_tokens == 8
            assert counter.used_cost_usd == total_cost == Decimal("0.00001300")
            assert counter.reserved_tokens == counter.reserved_cost_usd == 0


@pytest.mark.parametrize("input_tokens,output_tokens", [
    (None, None), (2, None), (None, 3), (-1, 3), (True, 3), (1.5, 3), ("2", 3), (2, 2**40),
])
def test_missing_or_malformed_usage_is_charged_conservatively(database, input_tokens, output_tokens):
    with database() as db:
        entry = settle(db, reserve(db).id, input_tokens=input_tokens, output_tokens=output_tokens)
        assert entry.accounting_quality == "conservative"
        assert entry.estimated_cost_usd == _RESERVED_COST
        assert entry.input_tokens is None or type(entry.input_tokens) is int
        assert entry.output_tokens is None or type(entry.output_tokens) is int
        for counter in counters(db):
            assert counter.used_tokens == 10
            assert counter.used_cost_usd == _RESERVED_COST
            assert counter.reserved_tokens == counter.reserved_cost_usd == 0


@pytest.mark.parametrize("outcome", ["timeout", "cancelled", "provider_error"])
def test_interrupted_attempts_do_not_refund_partial_reported_usage(database, outcome):
    with database() as db:
        entry = settle(db, reserve(db).id, outcome=outcome)
        assert entry.outcome == outcome
        assert entry.accounting_quality == "conservative"
        assert all(counter.used_tokens == 10 and counter.used_cost_usd == _RESERVED_COST for counter in counters(db))


@pytest.mark.parametrize("reported_input,reported_output", [(10, 10), (0, 10), (None, 20)])
def test_overrun_is_recorded_and_never_clipped(database, reported_input, reported_output):
    with database() as db:
        entry = settle(db, reserve(db, run_token_limit=10, run_cost_limit=_RESERVED_COST).id,
                       input_tokens=reported_input, output_tokens=reported_output)
        assert entry.outcome == "usage_overrun"
        assert entry.accounting_quality == "overrun"
        assert entry.input_tokens == reported_input
        assert entry.output_tokens == reported_output
        expected_tokens = (reported_input or 0) + reported_output
        expected_cost = Decimal((reported_input or 0) + reported_output * 2) / 1_000_000
        for counter in counters(db):
            assert counter.used_tokens == expected_tokens
            assert counter.used_cost_usd == expected_cost
            assert counter.reserved_tokens == 0
        with pytest.raises(BudgetExhausted):
            reserve(db)


def test_repeated_settlement_does_not_charge_twice(database):
    with database() as db:
        entry = settle(db, reserve(db).id)
        again = settle(db, entry.id, input_tokens=100, output_tokens=100, outcome="timeout")
        assert again.id == entry.id
        assert again.outcome == "succeeded"
        assert (again.input_tokens, again.output_tokens) == (2, 3)
        assert all(counter.used_tokens == 5 and counter.reserved_tokens == 0 for counter in counters(db))


def test_lower_limits_cannot_be_widened_by_a_later_call(database):
    with database() as db:
        reserve(db, run_token_limit=10)
        with pytest.raises(BudgetExhausted):
            reserve(db, run_token_limit=1000)
        run = next(counter for counter in counters(db) if counter.key.startswith("run:"))
        assert run.token_limit == 10
        assert run.reserved_tokens == 10


def test_rejected_attempt_rolls_back_other_scopes_and_preserves_lower_caps(database):
    with database() as db:
        reserve(db, run_id="other-run")
        before = {counter.key: (counter.reserved_tokens, counter.reserved_cost_usd) for counter in counters(db)}
        # The user key sorts last, so this failure must undo earlier increments.
        with pytest.raises(BudgetExhausted) as caught:
            reserve(db, user_day_tokens=15)
        assert caught.value.scope == "user_day"
        for counter in counters(db):
            assert (counter.reserved_tokens, counter.reserved_cost_usd) == before.get(counter.key, (0, Decimal(0)))
        with pytest.raises(BudgetExhausted):
            reserve(db, user_day_tokens=10_000)


def test_cost_limits_cannot_be_widened_and_fractional_units_are_conservative(database):
    with database() as db:
        reserve(db, run_cost_limit=_RESERVED_COST)
        with pytest.raises(BudgetExhausted):
            reserve(db, run_cost_limit=Decimal("100"))
        # A positive cost smaller than one storage unit rounds up, never free.
        entry = reserve(db, run_id="tiny", input_tokens=0, max_output_tokens=1,
                        output_price=Decimal("0.000001"))
        assert entry.reserved_cost_usd == Decimal("0.00000001")


def test_sqlite_cost_arithmetic_accepts_exact_boundary_without_float_drift(database):
    with database() as db:
        for _ in range(3):
            entry = reserve(db, input_tokens=0, max_output_tokens=1, output_price=Decimal("100000"),
                            run_cost_limit=Decimal("0.3"))
            settle(db, entry.id, input_tokens=0, output_tokens=1, output_price=Decimal("100000"))
        assert all(counter.used_cost_usd == Decimal("0.30000000") for counter in counters(db))
        with pytest.raises(BudgetExhausted):
            reserve(db, input_tokens=0, max_output_tokens=1, output_price=Decimal("100000"),
                    run_cost_limit=Decimal("0.3"))


def test_owner_run_scope_and_utc_daily_rollover(database):
    with database() as db:
        reserve(db, run_token_limit=10, user_day_tokens=10)
        # Equal run identifiers belong to separate owners, never a shared run.
        reserve(db, user_id="owner-two", run_token_limit=10, user_day_tokens=10)
        tomorrow_local = datetime(2026, 11, 30, 5, 30, tzinfo=timezone(timedelta(hours=5, minutes=30)))
        reserve(db, run_id="next-run", user_day_tokens=10, now=tomorrow_local)
        with pytest.raises(BudgetExhausted):
            reserve(db, run_id="run-one", now=tomorrow_local)
        keys = {counter.key for counter in counters(db)}
        assert "run:owner-one:run-one" in keys
        assert "run:owner-two:run-one" in keys
        assert "user:owner-one:2026-11-30" in keys
        assert "global:2026-11-30" in keys


def test_calls_without_run_use_daily_scopes_and_per_call_cap(database):
    with database() as db:
        entry = reserve(db, run_id=None, run_token_limit=10)
        assert len(entry.budget_keys) == 2
        assert all(not key.startswith("run:") for key in entry.budget_keys)
        reserve(db, run_id=None, run_token_limit=10)
        with pytest.raises(BudgetExhausted):
            reserve(db, run_id=None, run_token_limit=9)


def test_global_daily_cap_aggregates_across_owners(database):
    with database() as db:
        reserve(db, global_day_tokens=20)
        reserve(db, user_id="owner-two", global_day_tokens=20)
        with pytest.raises(BudgetExhausted) as caught:
            reserve(db, run_id="second-run", global_day_tokens=20)
        assert caught.value.scope == "global_day"
        global_counter = next(counter for counter in counters(db) if counter.key.startswith("global:"))
        assert global_counter.reserved_tokens == 20


@pytest.mark.parametrize("quota", [
    {"run_token_limit": 30}, {"global_day_cost": _RESERVED_COST * 3},
])
def test_concurrent_reservations_cannot_spend_the_same_remaining_budget(database, quota):
    barrier = Barrier(8)

    def compete(_index):
        with database() as db:
            barrier.wait(timeout=10)
            try:
                reserve(db, **quota)
                return "reserved"
            except BudgetExhausted:
                return "budget_exhausted"

    with ThreadPoolExecutor(max_workers=8) as workers:
        outcomes = list(workers.map(compete, range(8)))
    assert outcomes.count("reserved") == 3
    assert outcomes.count("budget_exhausted") == 5
    with database() as db:
        assert len(db.scalars(select(UsageEntry)).all()) == 8
        assert all(counter.reserved_tokens == 30 for counter in counters(db))
        assert all(counter.reserved_cost_usd == _RESERVED_COST * 3 for counter in counters(db))


def test_concurrent_settlements_apply_once(database):
    with database() as db:
        entry_id = reserve(db).id
    barrier = Barrier(4)

    def compete(_index):
        with database() as db:
            barrier.wait(timeout=10)
            return settle(db, entry_id).outcome

    with ThreadPoolExecutor(max_workers=4) as workers:
        assert list(workers.map(compete, range(4))) == ["succeeded"] * 4
    with database() as db:
        assert all(counter.used_tokens == 5 and counter.reserved_tokens == 0 for counter in counters(db))
        assert all(counter.used_cost_usd == Decimal("0.00000800") for counter in counters(db))


@pytest.mark.parametrize("changes", [
    {"input_tokens": -1}, {"input_tokens": True}, {"max_output_tokens": 0}, {"max_output_tokens": 1.5},
    {"run_token_limit": -1}, {"user_day_tokens": True}, {"global_day_tokens": 2**64},
    {"input_price": Decimal("NaN")}, {"output_price": Decimal("Infinity")},
    {"input_price": Decimal("-1")}, {"run_cost_limit": Decimal("-0.01")},
    {"user_day_cost": Decimal("NaN")}, {"global_day_cost": Decimal("1000001")},
])
def test_invalid_accounting_inputs_fail_closed_before_any_reservation(database, changes):
    with database() as db:
        with pytest.raises(ValueError):
            reserve(db, **changes)
        assert db.scalars(select(UsageEntry)).all() == []
        assert counters(db) == []


def test_failed_settlement_rolls_back_claim_and_all_counters(database):
    with database() as db:
        entry = reserve(db)
        # Simulate a corrupt/missing counter: the claim and earlier changes must
        # roll back together, leaving the call reserved and unavailable to spend.
        db.delete(db.get(BudgetCounter, "user:owner-one:2026-11-29"))
        db.commit()
        with pytest.raises(RuntimeError, match="budget_counter_invalid"):
            settle(db, entry.id)
        db.refresh(entry)
        assert entry.outcome == "reserved"
        assert all(counter.used_tokens == 0 and counter.reserved_tokens == 10 for counter in counters(db))
