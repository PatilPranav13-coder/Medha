"""Model selection and accounting around one normalized provider event stream."""
from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from decimal import Decimal
from threading import Lock

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.gateway.accounting import BudgetExhausted, reserve_call, settle_call
from app.gateway.adapters import ProviderAdapter, validated_provider_state
from app.gateway.models import ModelProfile
from app.gateway.profiles import TIERS, allowance_for, permitted
from app.gateway.security import redact_data
from app.gateway.types import GatewayEvent, GatewayRequest, ProviderError, ProviderProfile


@dataclass
class _Circuit:
    failures: int = 0
    opened_at: float | None = None


class CircuitBreaker:
    """Worker-local protection; budgets remain database-wide across workers."""

    def __init__(self, threshold: int = 3, cooldown_seconds: float = 30,
                 clock: Callable[[], float] = time.monotonic):
        self.threshold = threshold
        self.cooldown_seconds = cooldown_seconds
        self.clock = clock
        self._states: dict[str, _Circuit] = {}
        self._lock = Lock()

    def available(self, profile_id: str) -> bool:
        with self._lock:
            state = self._states.get(profile_id)
            return (state is None or state.opened_at is None
                    or self.clock() - state.opened_at >= self.cooldown_seconds)

    def success(self, profile_id: str) -> None:
        with self._lock:
            self._states.pop(profile_id, None)

    def failure(self, profile_id: str) -> None:
        with self._lock:
            state = self._states.setdefault(profile_id, _Circuit())
            state.failures += 1
            if state.failures >= self.threshold:
                state.opened_at = self.clock()


DEFAULT_BREAKER = CircuitBreaker()
TASK_TIERS = {"chat": "cheap", "summary": "cheap", "planning": "frontier",
              "verification": "frontier", "code": "standard", "research": "standard"}
ERROR_CODES = ProviderError.CODES
STOP_REASONS = {"stop", "end_turn", "tool_use", "tool_calls", "length", "max_tokens",
                "completed", "content_filter", "stop_sequence", "incomplete"}


def _error_code(code: object) -> str:
    return code if isinstance(code, str) and code in ERROR_CODES else "provider_error"


def estimate_input_tokens(request: GatewayRequest) -> int:
    # An intentionally conservative fallback; include serialized tool schemas and
    # per-message framing rather than assuming four characters always make a token.
    parts = {"messages": request.messages, "tools": request.tools}
    if request.response_schema is not None:
        parts["response_schema"] = request.response_schema
    encoded = json.dumps(parts,
                         ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return len(encoded) + 32 * len(request.messages) + 64


def fits_context(profile: ModelProfile, input_tokens: int, output_tokens: int) -> bool:
    return profile.max_output_tokens >= output_tokens and input_tokens + output_tokens + 256 <= profile.context_window


def input_price_for(profile: ModelProfile, cache_prefix: bool) -> Decimal:
    # Five-minute Anthropic cache writes can cost 1.25x base input. Never
    # count an assumed cache hit as spare budget.
    price = Decimal(profile.input_price_per_million)
    return price * Decimal("1.25") if cache_prefix and profile.provider == "anthropic_messages" else price


class Gateway:
    def __init__(self, db: Session, adapter=None, clock=time.monotonic,
                 sleep: Callable[[float], Awaitable] = asyncio.sleep,
                 breaker: CircuitBreaker | None = None):
        self.db = db
        self.adapter = adapter or ProviderAdapter()
        self.clock = clock
        self.sleep = sleep
        self.breaker = breaker or DEFAULT_BREAKER

    async def stream(self, user_id: str, run_id: str | None, request: GatewayRequest, *,
                     task_type: str = "chat", profile_id: str | None = None,
                     tier: str | None = None, run_token_limit: int = 20_000,
                     run_cost_limit: Decimal = Decimal("1"), allow_fallback: bool = True) -> AsyncIterator[GatewayEvent]:
        if not settings.agent_enabled:
            yield GatewayEvent("error", {"code": "agent_disabled"})
            return
        allowance = allowance_for(self.db, user_id)
        if (task_type not in TASK_TIERS or tier is not None and tier not in TIERS
                or allowance.max_tier not in TIERS):
            yield GatewayEvent("error", {"code": "invalid_routing_policy"})
            return
        if tier is not None and (TIERS[tier] > TIERS[allowance.max_tier]
                                 or tier == "frontier" and not settings.frontier_enabled):
            yield GatewayEvent("error", {"code": "profile_unavailable"})
            return
        all_profiles = list(self.db.scalars(select(ModelProfile).order_by(ModelProfile.id)))
        credential_envs = tuple(p.api_key_env for p in all_profiles if p.api_key_env)
        try:
            cleaned = redact_data(json.loads(json.dumps(request.messages, ensure_ascii=False, allow_nan=False)), credential_envs)
            tools = redact_data(json.loads(json.dumps(request.tools, ensure_ascii=False, allow_nan=False)), credential_envs)
            if (not isinstance(cleaned, list) or not cleaned or len(cleaned) > 512
                    or type(request.max_output_tokens) is not int or request.max_output_tokens < 1
                    or type(request.cache_prefix) is not bool
                    or (request.timeout_seconds is not None and
                        (type(request.timeout_seconds) is not int or not 1 <= request.timeout_seconds <= 3600))):
                raise ValueError
            schema = request.response_schema
            if schema is not None:
                if not isinstance(schema, dict) or schema.get("type") != "object":
                    raise ValueError
                schema = redact_data(json.loads(json.dumps(schema, allow_nan=False)), credential_envs)
            safe_request = GatewayRequest(cleaned, tools, request.max_output_tokens, request.cache_prefix, schema, request.timeout_seconds)
            input_tokens = estimate_input_tokens(safe_request)
            if input_tokens > 2_000_000:
                raise ValueError
        except (ValueError, TypeError):
            yield GatewayEvent("error", {"code": "invalid_model_request"})
            return
        desired = tier or TASK_TIERS[task_type]
        ceiling = min(TIERS[desired], TIERS[allowance.max_tier])
        eligible = [p for p in all_profiles if permitted(p, allowance, frontier_enabled=settings.frontier_enabled)
                    and (safe_request.response_schema is None or p.provider == "openai_compat")
                    and (not safe_request.tools or p.supports_tools)
                    and fits_context(p, input_tokens, safe_request.max_output_tokens)]
        selected_id = profile_id or allowance.preferred_profile_id
        selected = next((p for p in eligible if p.id == selected_id), None)
        if selected_id and selected is None:
            yield GatewayEvent("error", {"code": "profile_unavailable"})
            return
        if selected:
            if tier is not None and TIERS[selected.tier] > ceiling:
                yield GatewayEvent("error", {"code": "profile_unavailable"})
                return
            ceiling = TIERS[selected.tier]
        candidates = [p for p in eligible if TIERS[p.tier] <= ceiling]
        candidates.sort(key=lambda p: (p.id != selected_id, -TIERS[p.tier], p.id))
        if not allow_fallback:
            candidates = candidates[:1]
        if not candidates:
            yield GatewayEvent("error", {"code": "no_eligible_profile"})
            return
        last_error = {"code": "circuit_open"}
        attempted = 0
        for profile in candidates:
            if not self.breaker.available(profile.id):
                continue
            if attempted:
                await self.sleep(min(0.25 * (2 ** (attempted - 1)), 2.0))
            input_price = input_price_for(profile, safe_request.cache_prefix)
            try:
                entry = reserve_call(self.db, user_id=user_id, run_id=run_id, profile_id=profile.id,
                    task_type=task_type, input_tokens=input_tokens, max_output_tokens=safe_request.max_output_tokens,
                    input_price=input_price,
                    output_price=Decimal(profile.output_price_per_million),
                    run_token_limit=run_token_limit, run_cost_limit=Decimal(run_cost_limit),
                    user_day_tokens=allowance.daily_tokens, user_day_cost=allowance.daily_cost_usd,
                    global_day_tokens=settings.agent_global_daily_tokens,
                    global_day_cost=Decimal(settings.agent_global_daily_cost_usd))
            except BudgetExhausted:
                yield GatewayEvent("error", {"code": "budget_exhausted"})
                return
            except (ValueError, ArithmeticError):
                yield GatewayEvent("error", {"code": "invalid_budget_configuration"})
                return
            attempted += 1
            started = self.clock()
            observed_usage: dict = {}
            emitted_content = False
            emitted_characters = 0
            stop_data = None
            error = None
            outcome = "cancelled"
            provider_profile = ProviderProfile(profile.id, profile.provider, profile.base_url,
                profile.model, profile.api_key_env, profile.context_window, profile.max_output_tokens,
                profile.supports_tools, profile.supports_streaming)
            try:
                async for event in self.adapter.stream(provider_profile, safe_request):
                    if event.type == "usage":
                        observed_usage = event.data
                    elif event.type == "error":
                        error = {"code": _error_code(event.data.get("code")),
                                 "retryable": event.data.get("retryable", False) is True}
                        break
                    elif event.type == "stop":
                        reason = event.data.get("reason")
                        stop_data = {"reason": reason if isinstance(reason, str) and reason in STOP_REASONS else "stop"}
                        if "provider_state" in event.data:
                            state = validated_provider_state(event.data["provider_state"], provider_profile)
                            if state is not None:
                                stop_data["provider_state"] = state
                    elif event.type in {"text_delta", "tool_call"}:
                        emitted_characters += len(json.dumps(event.data, ensure_ascii=False))
                        if stop_data is not None or emitted_characters > settings.max_response_chars:
                            error = {"code": "output_limit_exceeded", "retryable": False}
                            break
                        emitted_content = True
                        data = redact_data(event.data, credential_envs)
                        yield GatewayEvent(event.type, {**data, "profile_id": profile.id})
                    else:
                        error = {"code": "invalid_provider_response", "retryable": False}
                        break
                if error is None and stop_data is None:
                    error = {"code": "incomplete_provider_stream", "retryable": False}
                outcome = error["code"] if error else "succeeded"
            except ProviderError as exc:
                error = {"code": _error_code(exc.code), "retryable": exc.retryable}
                outcome = error["code"]
            except Exception:
                error = {"code": "provider_error", "retryable": False}
                outcome = "provider_error"
            finally:
                settled = settle_call(self.db, entry.id, input_tokens=observed_usage.get("input_tokens"),
                    output_tokens=observed_usage.get("output_tokens"),
                    latency_ms=max(0, int((self.clock() - started) * 1000)), outcome=outcome,
                    input_price=input_price,
                    output_price=Decimal(profile.output_price_per_million))
            yield GatewayEvent("usage", {"input_tokens": settled.input_tokens,
                "output_tokens": settled.output_tokens, "estimated_cost_usd": str(settled.estimated_cost_usd),
                "accounting_quality": settled.accounting_quality, "profile_id": profile.id,
                "call_id": settled.id})
            if settled.outcome == "usage_overrun":
                yield GatewayEvent("error", {"code": "budget_exhausted"})
                return
            if error is None:
                self.breaker.success(profile.id)
                yield GatewayEvent("stop", {**(stop_data or {}), "profile_id": profile.id})
                return
            if error.get("retryable"):
                self.breaker.failure(profile.id)
            last_error = {"code": error["code"]}
            if emitted_content or not error.get("retryable"):
                yield GatewayEvent("error", last_error)
                return
        yield GatewayEvent("error", last_error)

    async def complete(self, *args, **kwargs) -> dict:
        result = {"text": "", "tool_calls": [], "usage": [], "profile_id": None, "stop_reason": None,
                  "provider_state": None}
        async for event in self.stream(*args, **kwargs):
            if event.type == "text_delta":
                result["text"] += event.data.get("text", "")
            elif event.type == "tool_call":
                result["tool_calls"].append(event.data)
            elif event.type == "usage":
                result["usage"].append(event.data)
            elif event.type == "stop":
                result["stop_reason"] = event.data.get("reason")
                result["provider_state"] = event.data.get("provider_state")
            elif event.type == "error":
                result["error"] = event.data
            result["profile_id"] = event.data.get("profile_id", result["profile_id"])
        return result
