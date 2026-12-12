"""Preserve the owner's requested web runtime across revisions and worker restarts."""
import sqlalchemy as sa
from alembic import op

revision = "0020_factory_runtime"
down_revision = "0019_login_lockout"
branch_labels = None
depends_on = None


def upgrade() -> None:
    columns = sa.inspect(op.get_bind()).get_columns("factory_runs")
    if not any(col["name"] == "web_runtime" for col in columns):
        op.add_column("factory_runs", sa.Column("web_runtime", sa.String(20), nullable=False, server_default="auto"))


def downgrade() -> None:
    op.drop_column("factory_runs", "web_runtime")
