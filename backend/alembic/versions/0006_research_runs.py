"""Persist bounded research runs and provenance."""
from alembic import op

from app.workflows.models import ResearchRun

revision = "0006_research_runs"
down_revision = "0005_document_provenance"
branch_labels = None
depends_on = None


def upgrade() -> None:
    ResearchRun.__table__.create(bind=op.get_bind(), checkfirst=True)


def downgrade() -> None:
    ResearchRun.__table__.drop(bind=op.get_bind(), checkfirst=True)
