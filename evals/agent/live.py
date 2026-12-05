"""Explicit owner-run inference with the application's real allowance and ledger.

Agent fixtures live in disposable databases. Inference does not: the canonical
gateway records every attempted call against the consenting owner's configured
profile, run, daily and global budgets. No credential value is copied into the
fixture database, and no fixture response can supply a real-model result.
"""
from __future__ import annotations

import asyncio
from contextlib import aclosing
from decimal import Decimal, InvalidOperation
import uuid

from sqlalchemy import select

from app.core.config import settings
from app.db import SessionLocal
from app.gateway.models import BudgetCounter, ModelProfile, UsageEntry
from app.gateway.profiles import profiles_for, validate_profile
from app.gateway.security import redact_data
from app.gateway.service import Gateway
from app.gateway.types import GatewayEvent
from app.models import User


class LiveConfigurationError(ValueError):
    """Public configuration failures contain a code, never connection details."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _tokens(value, maximum):
    if type(value) is not int or not 1 <= value <= maximum:
        raise LiveConfigurationError("invalid_evaluation_budget")
    return value


def _cost(value, maximum):
    try:
        if isinstance(value, bool):
            raise ValueError
        result = Decimal(str(value))
        if not result.is_finite() or not 0 <= result <= maximum:
            raise ValueError
        # Match the ledger's eight-decimal precision without rounding a cap up.
        from decimal import ROUND_FLOOR
        return result.quantize(Decimal("0.00000001"), rounding=ROUND_FLOOR)
    except (ValueError, TypeError, InvalidOperation):
        raise LiveConfigurationError("invalid_evaluation_budget") from None


class LiveGatewayBridge:
    """A sequential evaluation session, never a new grant or accounting scope.

Per-task caps can only narrow the task's own bounds. Suite caps narrow successive
canonical run reservations using their persisted used/reserved counters. The
canonical gateway still applies the owner's and deployment's daily caps and
rechecks profile permissions on every call. This object serializes concurrent
streams so they cannot reserve the same remaining suite allowance.
"""

    def __init__(self, user_id: str, profile_id: str, *, allow_live: bool = False,
                 max_tokens: int = 50_000, max_cost_usd: Decimal = Decimal("1"),
                 suite_max_tokens: int = 200_000, suite_max_cost_usd: Decimal = Decimal("5"),
                 session_factory=SessionLocal, gateway_factory=Gateway):
        if allow_live is not True:
            raise LiveConfigurationError("live_opt_in_required")
        if not settings.agent_enabled:
            raise LiveConfigurationError("agent_disabled")
        self.max_tokens = _tokens(max_tokens, 1_000_000)
        self.max_cost_usd = _cost(max_cost_usd, 1000)
        self.suite_max_tokens = _tokens(suite_max_tokens, 10**12)
        self.suite_max_cost_usd = _cost(suite_max_cost_usd, 1_000_000)
        self.session_factory = session_factory
        self.gateway_factory = gateway_factory
        self.user_id, self.profile_id = user_id, profile_id
        self._run_ids: dict[str, str] = {}
        self._lock = asyncio.Lock()
        try:
            with session_factory() as db:
                if not isinstance(user_id, str) or db.get(User, user_id) is None:
                    raise LiveConfigurationError("unknown_evaluation_owner")
                allowed = profiles_for(db, user_id)
                if profile_id not in {row.id for row in allowed}:
                    raise LiveConfigurationError("profile_unavailable")
                credential_envs = tuple(db.scalars(select(ModelProfile.api_key_env)))
                self.profile_rows = []
                for row in allowed:
                    data = {column.name: getattr(row, column.name) for column in ModelProfile.__table__.columns}
                    if redact_data(data, credential_envs) != data:
                        raise LiveConfigurationError("invalid_profile_metadata")
                    self.profile_rows.append(validate_profile(data))
        except LiveConfigurationError:
            raise
        except Exception:
            raise LiveConfigurationError("live_configuration_unavailable") from None
        self._profile_ids = frozenset(row["id"] for row in self.profile_rows)

    def factory(self, _fixture_db, _task, _script):
        """The fixture script and database are deliberately not inference inputs."""
        return _BoundGateway(self)

    def _mapped_run(self, run_id):
        if not isinstance(run_id, str) or not run_id or len(run_id) > 36:
            raise LiveConfigurationError("invalid_evaluation_run")
        return self._run_ids.setdefault(run_id, str(uuid.uuid4()))

    def _limits(self, db, ledger_run_id, requested_tokens, requested_cost):
        total_tokens, total_cost = 0, Decimal(0)
        current_tokens, current_cost = 0, Decimal(0)
        keys = {f"run:{self.user_id}:{item}" for item in self._run_ids.values()}
        for counter in db.scalars(select(BudgetCounter).where(BudgetCounter.key.in_(keys))):
            tokens = counter.used_tokens + counter.reserved_tokens
            cost = Decimal(counter.used_cost_usd) + Decimal(counter.reserved_cost_usd)
            total_tokens += tokens
            total_cost += cost
            if counter.key == f"run:{self.user_id}:{ledger_run_id}":
                current_tokens, current_cost = tokens, cost
        token_limit = min(self.max_tokens, requested_tokens,
                          current_tokens + max(0, self.suite_max_tokens - total_tokens))
        cost_limit = min(self.max_cost_usd, requested_cost,
                         current_cost + max(Decimal(0), self.suite_max_cost_usd - total_cost))
        return token_limit, cost_limit

    def usage_loader(self, fixture_run_id):
        ledger_run_id = self._run_ids.get(fixture_run_id)
        if ledger_run_id is None:
            return []
        try:
            with self.session_factory() as db:
                rows = db.scalars(select(UsageEntry).where(UsageEntry.user_id == self.user_id,
                    UsageEntry.run_id == ledger_run_id).order_by(UsageEntry.created_at, UsageEntry.id))
                return [{"profile_id": row.profile_id, "input_tokens": row.input_tokens,
                         "output_tokens": row.output_tokens, "estimated_cost_usd": str(row.estimated_cost_usd),
                         "reserved_tokens": row.reserved_tokens, "reserved_cost_usd": str(row.reserved_cost_usd),
                         "latency_ms": row.latency_ms, "outcome": row.outcome,
                         "accounting_quality": row.accounting_quality} for row in rows]
        except Exception:
            raise LiveConfigurationError("live_usage_unavailable") from None


class _BoundGateway:
    def __init__(self, bridge):
        self.bridge = bridge

    async def stream(self, _fixture_user_id, run_id, request, *, task_type="chat", profile_id=None,
                     tier=None, run_token_limit=20_000, run_cost_limit=Decimal("1")):
        bridge = self.bridge
        selected = profile_id or bridge.profile_id
        if selected not in bridge._profile_ids:
            yield GatewayEvent("error", {"code": "profile_unavailable"})
            return
        try:
            requested_tokens = _tokens(run_token_limit, 1_000_000)
            requested_cost = _cost(run_cost_limit, 1000)
            async with bridge._lock:
                mapped = bridge._mapped_run(run_id)
                with bridge.session_factory() as db:
                    # The owner may have been removed since pre-flight. Never
                    # create replacement identities or allowances to continue.
                    if db.get(User, bridge.user_id) is None:
                        yield GatewayEvent("error", {"code": "profile_unavailable"})
                        return
                    tokens, cost = bridge._limits(db, mapped, requested_tokens, requested_cost)
                    stream = bridge.gateway_factory(db).stream(bridge.user_id, mapped, request,
                        task_type=task_type, profile_id=selected, tier=tier,
                        run_token_limit=tokens, run_cost_limit=cost)
                    async with aclosing(stream):
                        async for event in stream:
                            yield event
        except asyncio.CancelledError:
            raise
        except Exception:
            # Includes database/transport setup failures; no exception string,
            # provider response, endpoint or credential enters the report.
            yield GatewayEvent("error", {"code": "live_evaluation_unavailable"})
