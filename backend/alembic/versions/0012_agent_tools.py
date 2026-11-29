"""Operator tool grants and private metadata-only execution audit."""
from alembic import op
import sqlalchemy as sa

revision = "0012_agent_tools"
down_revision = "0011_agent_context"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table("agent_tool_allowances",
        sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("tool_names", sa.JSON(), nullable=False),
        sa.Column("permissions", sa.JSON(), nullable=False),
        sa.Column("revision", sa.Integer(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False))
    op.create_table("agent_tool_audits",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("run_id", sa.String(36), sa.ForeignKey("agent_runs.id", ondelete="CASCADE"), nullable=False),
        sa.Column("step_id", sa.String(36), sa.ForeignKey("agent_steps.id", ondelete="CASCADE"), nullable=True),
        sa.Column("tool_name", sa.String(64), nullable=False),
        sa.Column("argument_hash", sa.String(64), nullable=False),
        sa.Column("action_hash", sa.String(64), nullable=False),
        sa.Column("policy_hash", sa.String(64), nullable=True),
        sa.Column("outcome", sa.String(32), nullable=False),
        sa.Column("approved_by", sa.String(36), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False))
    for column in ("user_id", "run_id", "step_id", "created_at"):
        op.create_index(f"ix_agent_tool_audits_{column}", "agent_tool_audits", [column])


def downgrade():
    op.drop_table("agent_tool_audits")
    op.drop_table("agent_tool_allowances")
