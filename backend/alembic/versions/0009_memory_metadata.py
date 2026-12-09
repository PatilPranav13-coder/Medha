"""Add typed, scored and expiring memory metadata.

Existing user-created memories remain valid semantic memories with user provenance.
"""
from alembic import op
import sqlalchemy as sa

revision = "0009_memory_metadata"
down_revision = "0008_public_workspaces"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("memories", sa.Column("kind", sa.String(24), nullable=False, server_default="semantic"))
    op.add_column("memories", sa.Column("importance", sa.Integer(), nullable=False, server_default="3"))
    op.add_column("memories", sa.Column("confidence", sa.Float(), nullable=False, server_default="1.0"))
    op.add_column("memories", sa.Column("source", sa.String(160), nullable=False, server_default="user"))
    op.add_column("memories", sa.Column("valid_until", sa.DateTime(timezone=True), nullable=True))
    op.create_index("ix_memories_user_kind", "memories", ["user_id", "kind"])
    op.create_index("ix_memories_valid_until", "memories", ["valid_until"])


def downgrade() -> None:
    op.drop_index("ix_memories_valid_until", table_name="memories")
    op.drop_index("ix_memories_user_kind", table_name="memories")
    op.drop_column("memories", "valid_until")
    op.drop_column("memories", "source")
    op.drop_column("memories", "confidence")
    op.drop_column("memories", "importance")
    op.drop_column("memories", "kind")
