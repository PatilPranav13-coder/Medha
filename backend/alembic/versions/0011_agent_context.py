"""Private content-addressed tool output for bounded agent context."""
from alembic import op
import sqlalchemy as sa

revision = "0011_agent_context"
down_revision = "0010_agent_sandbox"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table("agent_contents",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("run_id", sa.String(36), sa.ForeignKey("agent_runs.id", ondelete="CASCADE"), nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("tainted", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("run_id", "sha256", name="uq_agent_content_hash"))
    op.create_index("ix_agent_contents_user_id", "agent_contents", ["user_id"])
    op.create_index("ix_agent_contents_run_id", "agent_contents", ["run_id"])


def downgrade():
    op.drop_table("agent_contents")
