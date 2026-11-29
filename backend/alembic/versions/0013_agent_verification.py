"""Bind verifier evidence to approved criteria and exact candidate artifacts."""
import sqlalchemy as sa
from alembic import op

revision = "0013_agent_verification"
down_revision = "0012_agent_tools"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table("agent_verifications",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("run_id", sa.String(36), sa.ForeignKey("agent_runs.id", ondelete="CASCADE"), nullable=False),
        sa.Column("step_id", sa.String(36), sa.ForeignKey("agent_steps.id", ondelete="CASCADE"), nullable=False),
        sa.Column("round_index", sa.Integer(), nullable=False),
        sa.Column("criterion_index", sa.Integer(), nullable=False),
        sa.Column("criteria_hash", sa.String(64), nullable=False),
        sa.Column("artifact_hash", sa.String(64), nullable=False),
        sa.Column("candidate_hash", sa.String(64), nullable=False),
        sa.Column("workspace_hash", sa.String(64), nullable=True),
        sa.Column("verifier", sa.String(64), nullable=False),
        sa.Column("version", sa.String(32), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("assurance", sa.String(24), nullable=False),
        sa.Column("evidence", sa.JSON(), nullable=False),
        sa.Column("limitations", sa.JSON(), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("code", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("record_hash", sa.String(64), nullable=False),
        sa.UniqueConstraint("run_id", "round_index", "criterion_index", name="uq_agent_verification_criterion"))
    for column in ("user_id", "run_id", "step_id", "created_at"):
        op.create_index(f"ix_agent_verifications_{column}", "agent_verifications", [column])


def downgrade():
    op.drop_table("agent_verifications")
