"""Owner-scoped, read-only capability routing for intelligence requests."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from sqlalchemy.orm import Session

from app.factory import model_io
from app.gateway import service
from app.gateway.accounting import estimate_call_cost, remaining_budget
from app.gateway.benchmarks import benchmark_scores
from app.gateway.models import ModelProfile
from app.gateway.profiles import PROVIDERS, TIERS, allowance_for, credential_configured, profiles_for
from app.services import native_model

# These are measured task-bank categories, not estimates of end-to-end success.
_CATEGORY = {
    "chat": "multi_turn",
    "code": "coding",
    "research": "knowledge_reasoning",
    "verification": "knowledge_reasoning",
    "summary": "summarise_rewrite_translate",
    "planning": "instruction_following",
}


class RouteUnavailable(ValueError):
    """Stable reasons that disclose neither other owners' profiles nor balances."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


@dataclass(frozen=True, slots=True)
class ModelCapability:
    # Keep identity, provider, prices, tool support and token limits on the
    # authoritative profile. This internal snapshot never goes on the wire.
    profile: ModelProfile
    automatic_tasks: frozenset[str]
    supports_schema: bool
    configured: bool
    circuit_open: bool
    scores: dict[str, float]


def _configured(profile: ModelProfile) -> bool:
    if profile.provider == "medha_native":
        # This checks for a checkpoint and runtime without loading model weights.
        return bool(native_model.native_status()["configured"])
    return profile.provider in PROVIDERS and credential_configured(profile)


def capability_registry(db: Session, user_id: str) -> tuple[ModelCapability, ...]:
    """Only enabled profiles permitted for this owner can appear in the registry."""
    profiles = profiles_for(db, user_id)
    scores = benchmark_scores(profiles)
    return tuple(
        ModelCapability(
            profile=profile,
            automatic_tasks=frozenset(task for task, tier in service.TASK_TIERS.items()
                                      if TIERS[profile.tier] <= TIERS[tier]),
            supports_schema=profile.provider == "openai_compat",
            configured=_configured(profile),
            circuit_open=not service.DEFAULT_BREAKER.available(profile.id),
            scores=scores.get(profile.id, {}),
        )
        for profile in profiles
    )


def select_profile(
    db: Session, user_id: str, task_type: str, input_tokens: int, output_tokens: int, *,
    require_tools: bool = False, profile_id: str | None = None, factory: bool = False,
    require_schema: bool = False, run_token_limit: int = 20_000, run_cost_limit: Decimal | None = None,
    run_id: str | None = None, cache_prefix: bool = False, schema_input_tokens: int | None = None,
) -> ModelProfile:
    """Rank profiles before Gateway rechecks policy and reserves the actual call.

    For Factory, output_tokens is the minimum acceptable response length. Budget
    preflight uses the full response allocation of the selected worker profile.
    """
    if not service.settings.agent_enabled:
        raise RouteUnavailable("agent_disabled")
    if (not isinstance(task_type, str) or task_type not in _CATEGORY
            or type(input_tokens) is not int or not 0 <= input_tokens <= 2_000_000
            or type(output_tokens) is not int or not 1 <= output_tokens <= 2_000_000
            or type(run_token_limit) is not int
            or (schema_input_tokens is not None and (not factory or type(schema_input_tokens) is not int
                or not input_tokens <= schema_input_tokens <= 2_000_000))
            or any(type(flag) is not bool for flag in (require_tools, require_schema, factory, cache_prefix))
            or (profile_id is not None and (not isinstance(profile_id, str) or not profile_id))):
        raise RouteUnavailable("invalid_routing_policy")
    try:
        allowance = allowance_for(db, user_id)
    except (ArithmeticError, ValueError):
        raise RouteUnavailable("invalid_budget_configuration") from None
    selected = profile_id or allowance.preferred_profile_id
    candidates = [entry for entry in capability_registry(db, user_id)
                  if entry.configured and (not require_schema or entry.supports_schema)]
    if selected:
        # Follow the existing explicit/owner preference policy. Never silently
        # substitute another profile when this owner selection is unavailable.
        candidates = [entry for entry in candidates if entry.profile.id == selected]
        if not candidates:
            raise RouteUnavailable("profile_unavailable")
    else:
        candidates = [entry for entry in candidates if task_type in entry.automatic_tasks
                      and (not factory or model_io.auto_profile(entry.profile))]
        if not candidates:
            raise RouteUnavailable("no_eligible_profile")
    if require_tools:
        candidates = [entry for entry in candidates if entry.profile.supports_tools]
        if not candidates:
            raise RouteUnavailable("tools_not_supported")
    sizes: dict[str, tuple[int, int]] = {}
    for entry in candidates:
        size, output = input_tokens, output_tokens
        if factory:
            size, output, _ = model_io.call_limits(
                entry.profile, input_tokens, schema_input_tokens or input_tokens, model_io.planning_limit(run_token_limit),
            )
        if service.fits_context(entry.profile, size, output_tokens):
            sizes[entry.profile.id] = size, output
    candidates = [entry for entry in candidates if entry.profile.id in sizes]
    if not candidates:
        raise RouteUnavailable("context_limit")
    candidates = [entry for entry in candidates if not entry.circuit_open]
    if not candidates:
        raise RouteUnavailable("circuit_open")

    if run_cost_limit is None:
        run_cost_limit = allowance.daily_cost_usd if factory else Decimal("1")
    try:
        tokens, budget = remaining_budget(
            db, user_id=user_id, run_id=run_id, run_token_limit=run_token_limit, run_cost_limit=run_cost_limit,
            user_day_tokens=allowance.daily_tokens, user_day_cost=allowance.daily_cost_usd,
            global_day_tokens=service.settings.agent_global_daily_tokens,
            global_day_cost=Decimal(service.settings.agent_global_daily_cost_usd),
        )
        costs = {}
        for entry in candidates:
            profile = entry.profile
            size, output = sizes[profile.id]
            if output < output_tokens or size + output > tokens:
                continue
            cost = estimate_call_cost(size, output, service.input_price_for(profile, cache_prefix),
                                      profile.output_price_per_million)
            if cost <= budget:
                costs[profile.id] = cost
    except (ArithmeticError, ValueError):
        raise RouteUnavailable("invalid_budget_configuration") from None
    affordable = [entry for entry in candidates if entry.profile.id in costs]
    if not affordable:
        raise RouteUnavailable("budget_exhausted")

    def rank(entry: ModelCapability) -> tuple[bool, float, int, Decimal, int, int, str]:
        profile = entry.profile
        score = entry.scores.get(_CATEGORY[task_type])
        return (score is None, -score if score is not None else 0, -TIERS[profile.tier], costs[profile.id],
                -profile.context_window, -profile.max_output_tokens, profile.id)

    return min(affordable, key=rank).profile
