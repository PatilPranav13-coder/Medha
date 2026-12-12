"""Opt-in operator profiles and atomic owner/run/day usage accounting."""
from alembic import op
import sqlalchemy as sa

revision = "0008_agent_gateway"
down_revision = "0007_gateway_and_sessions"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table("model_profiles",
        sa.Column("id", sa.String(80), primary_key=True),
        sa.Column("provider", sa.String(32), nullable=False),
        sa.Column("base_url", sa.String(2000), nullable=False),
        sa.Column("model", sa.String(160), nullable=False),
        sa.Column("api_key_env", sa.String(120), nullable=False),
        sa.Column("context_window", sa.Integer(), nullable=False),
        sa.Column("max_output_tokens", sa.Integer(), nullable=False),
        sa.Column("input_price_per_million", sa.Numeric(20, 8), nullable=False),
        sa.Column("output_price_per_million", sa.Numeric(20, 8), nullable=False),
        sa.Column("supports_tools", sa.Boolean(), nullable=False),
        sa.Column("supports_streaming", sa.Boolean(), nullable=False),
        sa.Column("tier", sa.String(16), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False))
    op.create_table("user_model_allowances",
        sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("max_tier", sa.String(16), nullable=False),
        sa.Column("profile_ids", sa.JSON(), nullable=False),
        sa.Column("preferred_profile_id", sa.String(80), nullable=True),
        sa.Column("daily_tokens", sa.BigInteger(), nullable=False),
        sa.Column("daily_cost_usd", sa.Numeric(20, 8), nullable=False))
    op.create_table("gateway_budget_counters",
        sa.Column("key", sa.String(160), primary_key=True),
        sa.Column("token_limit", sa.BigInteger(), nullable=False),
        sa.Column("cost_limit_usd", sa.Numeric(20, 8), nullable=False),
        sa.Column("used_tokens", sa.BigInteger(), nullable=False),
        sa.Column("reserved_tokens", sa.BigInteger(), nullable=False),
        sa.Column("used_cost_usd", sa.Numeric(20, 8), nullable=False),
        sa.Column("reserved_cost_usd", sa.Numeric(20, 8), nullable=False))
    op.create_table("gateway_usage",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("run_id", sa.String(36), nullable=True),
        sa.Column("profile_id", sa.String(80), sa.ForeignKey("model_profiles.id"), nullable=False),
        sa.Column("task_type", sa.String(32), nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=True),
        sa.Column("output_tokens", sa.Integer(), nullable=True),
        sa.Column("estimated_cost_usd", sa.Numeric(20, 8), nullable=False),
        sa.Column("reserved_tokens", sa.Integer(), nullable=False),
        sa.Column("reserved_cost_usd", sa.Numeric(20, 8), nullable=False),
        sa.Column("budget_keys", sa.JSON(), nullable=False),
        sa.Column("latency_ms", sa.Integer(), nullable=False),
        sa.Column("outcome", sa.String(32), nullable=False),
        sa.Column("accounting_quality", sa.String(24), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True))
    for name in ("user_id", "run_id", "profile_id", "outcome", "created_at"):
        op.create_index("ix_gateway_usage_" + name, "gateway_usage", [name])


def downgrade():
    op.drop_table("gateway_usage")
    op.drop_table("gateway_budget_counters")
    op.drop_table("user_model_allowances")
    op.drop_table("model_profiles")
