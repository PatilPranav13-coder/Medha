"""Bind request decisions to existing owner, conversation and worker records."""
import sqlalchemy as sa
from alembic import op

revision = "0022_intelligence"
down_revision = "0021_developer_workers"


def upgrade() -> None:
    op.create_table(
        "intelligence_tasks",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("project_id", sa.String(36), sa.ForeignKey("projects.id", ondelete="CASCADE")),
        sa.Column("conversation_id", sa.String(36), sa.ForeignKey("conversations.id", ondelete="CASCADE")),
        sa.Column("message_id", sa.String(36), sa.ForeignKey("messages.id", ondelete="CASCADE")),
        sa.Column("factory_id", sa.String(36), sa.ForeignKey("factory_runs.id", ondelete="CASCADE")),
        sa.Column("lab_id", sa.String(36), sa.ForeignKey("research_runs.id", ondelete="CASCADE")),
        sa.Column("prompt_hash", sa.String(64), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("reason", sa.String(96)),
        sa.Column("classification", sa.JSON(), nullable=False),
        sa.Column("options", sa.JSON(), nullable=False),
        sa.Column("context_refs", sa.JSON(), nullable=False),
        sa.Column("routing", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_intelligence_tasks_user_id", "intelligence_tasks", ["user_id"])


def downgrade() -> None:
    op.drop_table("intelligence_tasks")
