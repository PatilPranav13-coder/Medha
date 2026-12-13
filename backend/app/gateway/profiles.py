"""Operator-managed profiles and owner-specific routing allowances."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.gateway.models import ModelProfile, UserModelAllowance
from app.gateway.security import redact_data, validate_endpoint, validate_env_name

TIERS = {"cheap": 0, "standard": 1, "frontier": 2}
PROVIDERS = {"openai_compat", "openai_responses", "anthropic_messages", "medha_native"}


@dataclass(frozen=True)
class Allowance:
    max_tier: str
    profile_ids: tuple[str, ...]
    preferred_profile_id: str | None
    daily_tokens: int
    daily_cost_usd: Decimal


def allowance_for(db: Session, user_id: str) -> Allowance:
    row = db.get(UserModelAllowance, user_id)
    if row:
        return Allowance(row.max_tier, tuple(row.profile_ids), row.preferred_profile_id,
                         row.daily_tokens, Decimal(row.daily_cost_usd))
    return Allowance("standard", (), None, settings.agent_daily_tokens,
                     Decimal(settings.agent_daily_cost_usd))


def permitted(profile: ModelProfile, allowance: Allowance, *, frontier_enabled: bool) -> bool:
    return bool(profile.enabled and profile.tier in TIERS and allowance.max_tier in TIERS
                and TIERS[profile.tier] <= TIERS[allowance.max_tier]
                and (profile.tier != "frontier" or frontier_enabled)
                and (not allowance.profile_ids or profile.id in allowance.profile_ids))


def profiles_for(db: Session, user_id: str) -> list[ModelProfile]:
    allowance = allowance_for(db, user_id)
    return [row for row in db.scalars(select(ModelProfile).order_by(ModelProfile.id))
            if permitted(row, allowance, frontier_enabled=settings.frontier_enabled)]


def credential_configured(profile: ModelProfile) -> bool:
    if profile.api_key_env:
        return bool(os.getenv(profile.api_key_env))
    return profile.provider in {"openai_compat", "medha_native"}


def profile_view(profile: ModelProfile) -> dict:
    value = {"id": profile.id, "provider": profile.provider, "model": profile.model,
            "context_window": profile.context_window, "max_output_tokens": profile.max_output_tokens,
            "input_price_per_million": str(profile.input_price_per_million),
            "output_price_per_million": str(profile.output_price_per_million),
            "supports_tools": profile.supports_tools, "supports_streaming": profile.supports_streaming,
            "tier": profile.tier, "enabled": profile.enabled,
            "credential_configured": credential_configured(profile),
            "live_verified": False}
    return redact_data(value, (profile.api_key_env,))


def validate_profile(data: dict) -> dict:
    allowed = {column.name for column in ModelProfile.__table__.columns}
    if set(data) - allowed or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", data.get("id", "")):
        raise ValueError("Invalid profile fields or identifier.")
    if data.get("provider") not in PROVIDERS or data.get("tier") not in TIERS:
        raise ValueError("Unsupported provider or tier.")
    if not isinstance(data.get("model"), str) or not 1 <= len(data["model"]) <= 160:
        raise ValueError("An operator-selected model identifier is required.")
    result = dict(data)
    if data["provider"] == "medha_native":
        if data.get("base_url") or data.get("api_key_env") or data.get("supports_tools") or data.get("supports_streaming"):
            raise ValueError("A native checkpoint profile uses local text generation without HTTP, tools or streaming.")
        result["base_url"] = ""
    else:
        result["base_url"] = validate_endpoint(data.get("base_url", ""))
    result["api_key_env"] = validate_env_name(data.get("api_key_env", ""))
    for key in ("context_window", "max_output_tokens"):
        if type(data.get(key)) is not int or not 1 <= data[key] <= 2_000_000:
            raise ValueError("Token limits must be positive bounded integers.")
    if result["max_output_tokens"] + 256 >= result["context_window"]:
        raise ValueError("Reserve space for input and context overhead.")
    for key in ("input_price_per_million", "output_price_per_million"):
        try:
            amount = Decimal(str(data.get(key, "0")))
        except Exception:
            raise ValueError("Invalid profile price.") from None
        if not amount.is_finite() or not 0 <= amount <= 1_000_000:
            raise ValueError("Profile prices must be finite and nonnegative.")
        result[key] = amount
    for key in ("enabled", "supports_tools", "supports_streaming"):
        if type(data.get(key)) is not bool:
            raise ValueError("Profile switches must be explicit booleans.")
    if redact_data(result, (result["api_key_env"],)) != result:
        raise ValueError("Credential material cannot be stored in a model profile.")
    return result


def seed_profiles(db: Session, path: Path) -> int:
    if path.stat().st_size > 128_000:
        raise ValueError("Profile configuration exceeds the size limit.")
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, list) or len(values) > 100:
        raise ValueError("Profile configuration must be a list of at most 100 profiles.")
    validated = [validate_profile(value) for value in values if isinstance(value, dict)]
    if len(validated) != len(values) or len({value["id"] for value in validated}) != len(values):
        raise ValueError("Profile entries must be distinct objects.")
    credential_envs = tuple([*(value["api_key_env"] for value in validated),
                            *db.scalars(select(ModelProfile.api_key_env))])
    if any(redact_data(value, credential_envs) != value for value in validated):
        raise ValueError("Credential material cannot be stored in a model profile.")
    for value in validated:
        row = db.get(ModelProfile, value["id"])
        if row is None:
            db.add(ModelProfile(**value))
        else:
            for key, item in value.items():
                setattr(row, key, item)
    db.commit()
    return len(values)
