"""Preserve private document originals and source provenance."""
import sqlalchemy as sa
from alembic import op

revision = "0005_document_provenance"
down_revision = "0004_saved_searches"
branch_labels = None
depends_on = None


def upgrade() -> None:
    existing = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("documents")}
    columns = [
        sa.Column("storage_key", sa.String(100), nullable=True),
        sa.Column("sha256", sa.String(64), nullable=True),
        sa.Column("source_url", sa.String(2000), nullable=False, server_default=""),
        sa.Column("license_label", sa.String(160), nullable=False, server_default=""),
        sa.Column("retrieved_at", sa.DateTime(timezone=True), nullable=True),
    ]
    for column in columns:
        if column.name not in existing:
            op.add_column("documents", column)
    chunk_columns = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("document_chunks")}
    if "embedding_model" not in chunk_columns:
        op.add_column("document_chunks", sa.Column("embedding_model", sa.String(160), nullable=True))


def downgrade() -> None:
    chunk_columns = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("document_chunks")}
    if "embedding_model" in chunk_columns:
        with op.batch_alter_table("document_chunks") as batch:
            batch.drop_column("embedding_model")
    existing = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("documents")}
    with op.batch_alter_table("documents") as batch:
        for name in ("retrieved_at", "license_label", "source_url", "sha256", "storage_key"):
            if name in existing:
                batch.drop_column(name)
