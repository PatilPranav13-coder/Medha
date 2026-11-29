"""Separate-worker sandbox queue and atomic private workspace pointers."""
from alembic import op
import sqlalchemy as sa

revision = "0010_agent_sandbox"
down_revision = "0009_agent_runs"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table("sandbox_workspaces",
        sa.Column("run_id", sa.String(36), sa.ForeignKey("agent_runs.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("revision", sa.String(64), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False))
    op.create_index("ix_sandbox_workspaces_user_id", "sandbox_workspaces", ["user_id"])
    op.create_table("sandbox_jobs",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("run_id", sa.String(36), sa.ForeignKey("agent_runs.id", ondelete="CASCADE"), nullable=False),
        sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("action_id", sa.String(64), nullable=False),
        sa.Column("agent_claim_token", sa.String(36), nullable=False),
        sa.Column("operation", sa.String(32), nullable=False),
        sa.Column("specification", sa.JSON(), nullable=False),
        sa.Column("specification_hash", sa.String(64), nullable=False),
        sa.Column("state", sa.String(24), nullable=False),
        sa.Column("result", sa.JSON(), nullable=True),
        sa.Column("cancel_requested", sa.Boolean(), nullable=False),
        sa.Column("lease_token", sa.String(36), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("run_id", "action_id", name="uq_sandbox_action"))
    for name in ("run_id", "user_id", "state", "lease_expires_at", "created_at"):
        op.create_index("ix_sandbox_jobs_" + name, "sandbox_jobs", [name])


def downgrade():
    op.drop_table("sandbox_jobs")
    op.drop_table("sandbox_workspaces")
