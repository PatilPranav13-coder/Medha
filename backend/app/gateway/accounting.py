"""Atomic, conservative accounting for each individual provider attempt.

Use a short-lived session for reservations and settlements, which commit before
returning. No provider request may start until ``reserve_call`` has returned.
Money has eight fractional digits; comparisons use integral units because SQLite
does not implement PostgreSQL's exact NUMERIC arithmetic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR, localcontext
import re

from sqlalchemy import BigInteger, Numeric, SQLColumnExpression, case, cast, func, literal, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session
from sqlalchemy.sql.elements import ColumnElement

from app.gateway.models import BudgetCounter, UsageEntry
from app.models import new_id, utc_now

_QUANTUM = Decimal("0.00000001")
_SCALE = 100_000_000
_MAX_COUNT = 2**31 - 1
_MAX_QUOTA_TOKENS = 10**12
# At this bound SQLite's floating representation is well within half a currency
# unit after scaling. Larger quotas need an integer-currency schema migration.
_MAX_QUOTA_USD = Decimal("1000000")
_MAX_PRICE = Decimal("1000000")
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
_OUTCOME = re.compile(r"[a-z][a-z0-9_]{0,31}\Z")


@dataclass
class BudgetExhausted(Exception):
    """A stable error without user IDs, prompts, balances, or credentials."""

    scope: str
    code: str = field(default="budget_exhausted", init=False)

    def __str__(self) -> str:
        return f"{self.code}: {self.scope}"


@dataclass(frozen=True)
class _Scope:
    key: str
    name: str
    tokens: int
    cost: Decimal


def _count(value: int, *, maximum: int, positive: bool = False) -> int:
    if type(value) is not int or value < int(positive) or value > maximum:
        raise ValueError("invalid_accounting_count")
    return value


def _money(value: Decimal, *, maximum: Decimal, rounding: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int)):
        raise ValueError("invalid_accounting_amount")
    try:
        amount = Decimal(value)
        if not amount.is_finite() or amount < 0 or amount > maximum:
            raise ValueError("invalid_accounting_amount")
        return amount.quantize(_QUANTUM, rounding=rounding)
    except (InvalidOperation, OverflowError):
        raise ValueError("invalid_accounting_amount") from None


def _identifier(value: str, maximum: int) -> str:
    if not isinstance(value, str) or len(value) > maximum or not _IDENTIFIER.fullmatch(value):
        raise ValueError("invalid_accounting_identifier")
    return value


def _cost(input_tokens: int, output_tokens: int, input_price: Decimal, output_price: Decimal) -> Decimal:
    with localcontext() as context:
        context.prec = 40
        return ((input_tokens * input_price + output_tokens * output_price) / 1_000_000).quantize(
            _QUANTUM, rounding=ROUND_CEILING,
        )


def _units(amount: Decimal) -> int:
    return int(amount * _SCALE)


def _db_units(column: SQLColumnExpression[Decimal]) -> ColumnElement[int]:
    return cast(func.round(column * _SCALE), BigInteger)


def _db_money(units: SQLColumnExpression[int]) -> ColumnElement[Decimal]:
    return cast(units, Numeric(30, 0)) / literal(Decimal(_SCALE), type_=Numeric(12, 0))


def _ensure_counter(db: Session, scope: _Scope) -> None:
    dialect = db.get_bind().dialect.name
    if dialect not in {"sqlite", "postgresql"}:
        raise ValueError("unsupported_accounting_database")
    insert = sqlite_insert if dialect == "sqlite" else pg_insert
    statement = insert(BudgetCounter).values(
        key=scope.key, token_limit=scope.tokens, cost_limit_usd=scope.cost,
        used_tokens=0, reserved_tokens=0, used_cost_usd=Decimal(0), reserved_cost_usd=Decimal(0),
    ).on_conflict_do_nothing(index_elements=[BudgetCounter.key])
    db.execute(statement)
    # A later caller can tighten a limit, but cannot increase an established cap.
    # This update also obtains the row lock before the reservation savepoint.
    db.execute(update(BudgetCounter).where(BudgetCounter.key == scope.key).values(
        token_limit=case((BudgetCounter.token_limit > scope.tokens, scope.tokens), else_=BudgetCounter.token_limit),
        cost_limit_usd=case(
            (_db_units(BudgetCounter.cost_limit_usd) > _units(scope.cost), scope.cost),
            else_=BudgetCounter.cost_limit_usd,
        ),
    ).execution_options(synchronize_session=False))


def _daily_scopes(
    user_id: str, timestamp: datetime, user_tokens: int, user_cost: Decimal, global_tokens: int, global_cost: Decimal,
) -> list[_Scope]:
    day = timestamp.date().isoformat()
    return [
        _Scope(f"user:{user_id}:{day}", "user_day", _count(user_tokens, maximum=_MAX_QUOTA_TOKENS),
               _money(user_cost, maximum=_MAX_QUOTA_USD, rounding=ROUND_FLOOR)),
        _Scope(f"global:{day}", "global_day", _count(global_tokens, maximum=_MAX_QUOTA_TOKENS),
               _money(global_cost, maximum=_MAX_QUOTA_USD, rounding=ROUND_FLOOR)),
    ]


def remaining_budget(
    db: Session, *, user_id: str, user_day_tokens: int, user_day_cost: Decimal,
    global_day_tokens: int, global_day_cost: Decimal, run_token_limit: int, run_cost_limit: Decimal,
    run_id: str | None = None,
) -> tuple[int, Decimal]:
    """Read-only preflight. Only reserve_call can authorize an actual provider attempt."""
    user_id = _identifier(user_id, 36)
    tokens = _count(run_token_limit, maximum=_MAX_QUOTA_TOKENS)
    cost = _money(run_cost_limit, maximum=_MAX_QUOTA_USD, rounding=ROUND_FLOOR)
    scopes = _daily_scopes(user_id, utc_now(), user_day_tokens, user_day_cost, global_day_tokens, global_day_cost)
    if run_id is not None:
        scopes.append(_Scope(f"run:{user_id}:{_identifier(run_id, 36)}", "run", tokens, cost))
    rows = db.scalars(select(BudgetCounter).where(
        BudgetCounter.key.in_([scope.key for scope in scopes])
    ).execution_options(populate_existing=True))
    counters = {row.key: row for row in rows}
    for scope in scopes:
        available_tokens, available_cost = scope.tokens, scope.cost
        if row := counters.get(scope.key):
            # An established cap cannot be raised by a later configuration change.
            available_tokens = min(scope.tokens, row.token_limit) - row.used_tokens - row.reserved_tokens
            available_cost = min(scope.cost, row.cost_limit_usd) - row.used_cost_usd - row.reserved_cost_usd
        tokens, cost = min(tokens, available_tokens), min(cost, available_cost)
    return tokens, cost


def estimate_call_cost(
    input_tokens: int, output_tokens: int, input_price: Decimal, output_price: Decimal,
) -> Decimal:
    """Apply the same upward rounding to prices and charges as a gateway reservation."""
    return _cost(input_tokens, output_tokens, _money(input_price, maximum=_MAX_PRICE, rounding=ROUND_CEILING),
                 _money(output_price, maximum=_MAX_PRICE, rounding=ROUND_CEILING))


def reserve_call(
    db: Session, *, user_id: str, run_id: str | None, profile_id: str, task_type: str,
    input_tokens: int, max_output_tokens: int, input_price: Decimal, output_price: Decimal,
    run_token_limit: int, run_cost_limit: Decimal, user_day_tokens: int, user_day_cost: Decimal,
    global_day_tokens: int, global_day_cost: Decimal, now: datetime | None = None,
) -> UsageEntry:
    """Reserve all scopes atomically, recording rejected attempts without charge.

    A missing run ID means the run bounds are per-call bounds. User/global daily
    counters still apply. Daily keys use UTC, and a run counter includes its owner.
    Lower limits persist even when a reservation is rejected; increments do not.
    """
    user_id = _identifier(user_id, 36)
    run_id = _identifier(run_id, 36) if run_id is not None else None
    profile_id = _identifier(profile_id, 80)
    task_type = _identifier(task_type, 32)
    input_tokens = _count(input_tokens, maximum=_MAX_COUNT)
    max_output_tokens = _count(max_output_tokens, maximum=_MAX_COUNT, positive=True)
    tokens = _count(input_tokens + max_output_tokens, maximum=_MAX_COUNT)
    cost = estimate_call_cost(input_tokens, max_output_tokens, input_price, output_price)
    run_token_limit = _count(run_token_limit, maximum=_MAX_QUOTA_TOKENS)
    run_cost_limit = _money(run_cost_limit, maximum=_MAX_QUOTA_USD, rounding=ROUND_FLOOR)
    timestamp = now if now is not None else utc_now()
    if not isinstance(timestamp, datetime):
        raise ValueError("invalid_accounting_time")
    timestamp = timestamp.replace(tzinfo=timezone.utc) if timestamp.tzinfo is None else timestamp.astimezone(timezone.utc)
    scopes = _daily_scopes(user_id, timestamp, user_day_tokens, user_day_cost, global_day_tokens, global_day_cost)
    if run_id is not None:
        scopes.append(_Scope(f"run:{user_id}:{run_id}", "run", run_token_limit, run_cost_limit))
    scopes.sort(key=lambda scope: scope.key)
    entry = UsageEntry(
        id=new_id(), user_id=user_id, run_id=run_id, profile_id=profile_id, task_type=task_type,
        input_tokens=None, output_tokens=None, estimated_cost_usd=Decimal(0),
        reserved_tokens=tokens, reserved_cost_usd=cost,
        budget_keys=[scope.key for scope in scopes], latency_ms=0, outcome="reserved",
        accounting_quality="conservative", created_at=timestamp,
    )
    try:
        for scope in scopes:
            _ensure_counter(db, scope)
        try:
            # Roll back every increment if any scope rejects the call, while
            # preserving the lower policy limits outside this savepoint.
            with db.begin_nested():
                if tokens > run_token_limit or cost > run_cost_limit:
                    raise BudgetExhausted("run")
                for scope in scopes:
                    result = db.execute(update(BudgetCounter).where(
                        BudgetCounter.key == scope.key,
                        BudgetCounter.used_tokens + BudgetCounter.reserved_tokens + tokens <= BudgetCounter.token_limit,
                        _db_units(BudgetCounter.used_cost_usd) + _db_units(BudgetCounter.reserved_cost_usd)
                        + _units(cost) <= _db_units(BudgetCounter.cost_limit_usd),
                    ).values(
                        reserved_tokens=BudgetCounter.reserved_tokens + tokens,
                        reserved_cost_usd=_db_money(_db_units(BudgetCounter.reserved_cost_usd) + _units(cost)),
                    ).execution_options(synchronize_session=False))
                    if result.rowcount != 1:
                        raise BudgetExhausted(scope.name)
                db.add(entry)
                db.flush()
        except BudgetExhausted:
            rejected = UsageEntry(
                id=entry.id, user_id=user_id, run_id=run_id, profile_id=profile_id, task_type=task_type,
                input_tokens=0, output_tokens=0, estimated_cost_usd=Decimal(0),
                reserved_tokens=0, reserved_cost_usd=Decimal(0), budget_keys=[], latency_ms=0,
                outcome="budget_exhausted", accounting_quality="not_called", created_at=timestamp,
                completed_at=timestamp,
            )
            db.add(rejected)
            db.commit()
            raise
        db.commit()
        db.refresh(entry)
        return entry
    except BudgetExhausted:
        raise
    except Exception:
        db.rollback()
        raise


def _reported_count(value: int | None) -> int | None:
    return value if type(value) is int and 0 <= value <= _MAX_COUNT else None


def settle_call(
    db: Session, entry_id: str, *, input_tokens: int | None, output_tokens: int | None,
    latency_ms: int, outcome: str, input_price: Decimal, output_price: Decimal,
) -> UsageEntry:
    """Settle once; missing usage and interrupted calls consume their reservation.

    Valid usage above the reservation is recorded honestly as ``usage_overrun``;
    the gateway must stop the run. The overrun is not clipped to its reservation.
    A second settlement returns the original record without changing counters.
    """
    entry_id = _identifier(entry_id, 36)
    latency_ms = _count(latency_ms, maximum=_MAX_COUNT)
    if not isinstance(outcome, str) or not _OUTCOME.fullmatch(outcome) or outcome in {"reserved", "settling"}:
        raise ValueError("invalid_accounting_outcome")
    input_price = _money(input_price, maximum=_MAX_PRICE, rounding=ROUND_CEILING)
    output_price = _money(output_price, maximum=_MAX_PRICE, rounding=ROUND_CEILING)
    reported_input, reported_output = _reported_count(input_tokens), _reported_count(output_tokens)
    try:
        # The conditional update is the claim, including on SQLite, where a
        # SELECT FOR UPDATE would provide no exclusion between settlements.
        claimed = db.execute(update(UsageEntry).where(
            UsageEntry.id == entry_id, UsageEntry.outcome == "reserved",
        ).values(outcome="settling").execution_options(synchronize_session=False))
        entry = db.get(UsageEntry, entry_id, populate_existing=True)
        if entry is None:
            raise ValueError("usage_entry_not_found")
        if claimed.rowcount != 1:
            db.commit()
            return entry
        known_tokens = (reported_input or 0) + (reported_output or 0)
        known_cost = _cost(reported_input or 0, reported_output or 0, input_price, output_price)
        complete = outcome == "succeeded" and reported_input is not None and reported_output is not None
        charged_tokens = known_tokens if complete else max(known_tokens, entry.reserved_tokens)
        charged_cost = known_cost if complete else max(known_cost, entry.reserved_cost_usd)
        overrun = charged_tokens > entry.reserved_tokens or charged_cost > entry.reserved_cost_usd
        for key in sorted(entry.budget_keys):
            result = db.execute(update(BudgetCounter).where(
                BudgetCounter.key == key,
                BudgetCounter.reserved_tokens >= entry.reserved_tokens,
                _db_units(BudgetCounter.reserved_cost_usd) >= _units(entry.reserved_cost_usd),
            ).values(
                reserved_tokens=BudgetCounter.reserved_tokens - entry.reserved_tokens,
                used_tokens=BudgetCounter.used_tokens + charged_tokens,
                reserved_cost_usd=_db_money(
                    _db_units(BudgetCounter.reserved_cost_usd) - _units(entry.reserved_cost_usd),
                ),
                used_cost_usd=_db_money(_db_units(BudgetCounter.used_cost_usd) + _units(charged_cost)),
            ).execution_options(synchronize_session=False))
            if result.rowcount != 1:
                raise RuntimeError("budget_counter_invalid")
        entry.input_tokens = reported_input
        entry.output_tokens = reported_output
        entry.estimated_cost_usd = charged_cost
        entry.latency_ms = latency_ms
        entry.outcome = "usage_overrun" if overrun else outcome
        entry.accounting_quality = "overrun" if overrun else "reported" if complete else "conservative"
        entry.completed_at = utc_now()
        db.commit()
        db.refresh(entry)
        return entry
    except Exception:
        db.rollback()
        raise
