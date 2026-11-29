"""Add project paper collections to an existing or new Medha workspace."""
import sqlalchemy as sa
from alembic import op

revision = "0002_saved_papers"
down_revision = "0001_initial"
branch_labels = None
depends_on = None

metadata = sa.MetaData()
sa.Table("projects", metadata, sa.Column("id", sa.String(36), primary_key=True))
papers = sa.Table(
    "saved_papers", metadata,
    sa.Column("id", sa.String(36), primary_key=True),
    sa.Column("project_id", sa.String(36), sa.ForeignKey("projects.id", ondelete="CASCADE"), nullable=False),
    sa.Column("identity", sa.String(64), nullable=False),
    sa.Column("paper", sa.JSON(), nullable=False),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.UniqueConstraint("project_id", "identity", name="uq_saved_papers_project_identity"),
    sa.Index("ix_saved_papers_project_id", "project_id"),
)


def upgrade() -> None:
    # 0001 used current ORM metadata; it can create this table on a fresh install.
    papers.create(op.get_bind(), checkfirst=True)


def downgrade() -> None:
    papers.drop(op.get_bind(), checkfirst=True)
