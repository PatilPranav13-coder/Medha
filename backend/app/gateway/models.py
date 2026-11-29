"""Portable gateway metadata. Credential values never belong in these tables."""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from sqlalchemy import JSON, BigInteger, Boolean, DateTime, ForeignKey, Integer, Numeric, String
from sqlalchemy.orm import Mapped, mapped_column

from app.models import Base, new_id, utc_now


class ModelProfile(Base):
    __tablename__ = "model_profiles"

    id: Mapped[str] = mapped_column(String(80), primary_key=True)
    provider: Mapped[str] = mapped_column(String(32))
    base_url: Mapped[str] = mapped_column(String(2000))
    model: Mapped[str] = mapped_column(String(160))
    api_key_env: Mapped[str] = mapped_column(String(120), default="")
    context_window: Mapped[int] = mapped_column(Integer, default=8192)
    max_output_tokens: Mapped[int] = mapped_column(Integer, default=1024)
    input_price_per_million: Mapped[Decimal] = mapped_column(Numeric(20, 8), default=Decimal("0"))
    output_price_per_million: Mapped[Decimal] = mapped_column(Numeric(20, 8), default=Decimal("0"))
    supports_tools: Mapped[bool] = mapped_column(Boolean, default=True)
    supports_streaming: Mapped[bool] = mapped_column(Boolean, default=True)
    tier: Mapped[str] = mapped_column(String(16), default="standard")
    enabled: Mapped[bool] = mapped_column(Boolean, default=False)


class UserModelAllowance(Base):
    __tablename__ = "user_model_allowances"

    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    max_tier: Mapped[str] = mapped_column(String(16), default="standard")
    profile_ids: Mapped[list[str]] = mapped_column(JSON, default=list)
    preferred_profile_id: Mapped[str | None] = mapped_column(String(80), nullable=True)
    daily_tokens: Mapped[int] = mapped_column(BigInteger, default=0)
    daily_cost_usd: Mapped[Decimal] = mapped_column(Numeric(20, 8), default=Decimal("0"))


class UsageEntry(Base):
    __tablename__ = "gateway_usage"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    run_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    profile_id: Mapped[str] = mapped_column(ForeignKey("model_profiles.id"), index=True)
    task_type: Mapped[str] = mapped_column(String(32))
    input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    estimated_cost_usd: Mapped[Decimal] = mapped_column(Numeric(20, 8), default=Decimal("0"))
    reserved_tokens: Mapped[int] = mapped_column(Integer, default=0)
    reserved_cost_usd: Mapped[Decimal] = mapped_column(Numeric(20, 8), default=Decimal("0"))
    budget_keys: Mapped[list[str]] = mapped_column(JSON, default=list)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    outcome: Mapped[str] = mapped_column(String(32), default="reserved", index=True)
    accounting_quality: Mapped[str] = mapped_column(String(24), default="conservative")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class BudgetCounter(Base):
    __tablename__ = "gateway_budget_counters"

    key: Mapped[str] = mapped_column(String(160), primary_key=True)
    token_limit: Mapped[int] = mapped_column(BigInteger)
    cost_limit_usd: Mapped[Decimal] = mapped_column(Numeric(20, 8))
    used_tokens: Mapped[int] = mapped_column(BigInteger, default=0)
    reserved_tokens: Mapped[int] = mapped_column(BigInteger, default=0)
    used_cost_usd: Mapped[Decimal] = mapped_column(Numeric(20, 8), default=Decimal("0"))
    reserved_cost_usd: Mapped[Decimal] = mapped_column(Numeric(20, 8), default=Decimal("0"))
