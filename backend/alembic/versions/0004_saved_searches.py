"""Add project-owned research saved searches."""
import sqlalchemy as sa
from alembic import op

revision = "0004_saved_searches"
down_revision = "0003_evidence_pages"
branch_labels = None
depends_on = None

metadata = sa.MetaData()
sa.Table("projects", metadata, sa.Column("id", sa.String(36), primary_key=True))
searches = sa.Table(
    "saved_searches", metadata,
    sa.Column("id", sa.String(36), primary_key=True),
    sa.Column("project_id", sa.String(36), sa.ForeignKey("projects.id", ondelete="CASCADE"), nullable=False),
    sa.Column("query", sa.String(300), nullable=False),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.UniqueConstraint("project_id", "query", name="uq_saved_search_project_query"),
    sa.Index("ix_saved_searches_project_id", "project_id"),
)


def upgrade() -> None:
    searches.create(op.get_bind(), checkfirst=True)


def downgrade() -> None:
    searches.drop(op.get_bind(), checkfirst=True)
