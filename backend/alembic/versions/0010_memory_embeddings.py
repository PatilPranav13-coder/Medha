"""Add optional semantic embeddings to memory records.

Embeddings remain disabled by default; JSON storage keeps SQLite test/dev parity.
"""
from alembic import op
import sqlalchemy as sa

revision = "0010_memory_embeddings"
down_revision = "0009_memory_metadata"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("memories", sa.Column("embedding", sa.JSON(), nullable=True))
    op.add_column("memories", sa.Column("embedding_model", sa.String(160), nullable=True))


def downgrade() -> None:
    op.drop_column("memories", "embedding_model")
    op.drop_column("memories", "embedding")
