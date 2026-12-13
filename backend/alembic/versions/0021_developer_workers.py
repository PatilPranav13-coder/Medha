"""Bind application builds to their selected runtime and advertise measured worker capability."""
import sqlalchemy as sa
from alembic import op

revision = "0021_developer_workers"
down_revision = "0020_factory_runtime"


def upgrade() -> None:
    additions = [
        ("factory_runs", sa.Column("resume_status", sa.String(32))),
        ("factory_worker_heartbeats", sa.Column("runtimes", sa.JSON(), nullable=True)),
    ]
    for table, column in additions:
        if column.name not in {c["name"] for c in sa.inspect(op.get_bind()).get_columns(table)}:
            op.add_column(table, column)


def downgrade() -> None:
    op.drop_column("factory_worker_heartbeats", "runtimes")
    op.drop_column("factory_runs", "resume_status")
