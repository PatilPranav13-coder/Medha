"""Track private project plugins and the origin of generated files."""
from alembic import op
import sqlalchemy as sa

revision = "0009_project_library"
down_revision = "0008_account_settings"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("documents", sa.Column("producer", sa.String(40), nullable=True))
    op.add_column("documents", sa.Column("library_key", sa.String(100), nullable=True))
    op.create_index("ux_document_library_source", "documents", ["project_id", "library_key"], unique=True)
    op.create_table("project_plugins",
                    sa.Column("project_id", sa.String(36), sa.ForeignKey("projects.id", ondelete="CASCADE"), primary_key=True),
                    sa.Column("plugin_id", sa.String(40), primary_key=True))


def downgrade():
    op.drop_table("project_plugins")
    op.drop_index("ux_document_library_source", table_name="documents")
    op.drop_column("documents", "library_key")
    op.drop_column("documents", "producer")
