"""Preserve PDF page numbers in document chunk records."""
import sqlalchemy as sa
from alembic import op

revision = "0003_evidence_pages"
down_revision = "0002_saved_papers"
branch_labels = None
depends_on = None


def _has_page() -> bool:
    return any(column["name"] == "page_number"
               for column in sa.inspect(op.get_bind()).get_columns("document_chunks"))


def upgrade() -> None:
    # 0001 uses live ORM metadata and already includes new columns on fresh installs.
    if not _has_page():
        op.add_column("document_chunks", sa.Column("page_number", sa.Integer(), nullable=True))


def downgrade() -> None:
    if _has_page():
        with op.batch_alter_table("document_chunks") as batch:
            batch.drop_column("page_number")
