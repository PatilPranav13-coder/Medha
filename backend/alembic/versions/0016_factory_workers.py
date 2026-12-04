"""Record bounded-lifetime coordinator and builder health."""
import sqlalchemy as sa
from alembic import op

revision = "0016_factory_workers"
down_revision = "0015_app_factory"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table("factory_worker_heartbeats",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("role", sa.String(20), nullable=False),
        sa.Column("last_seen", sa.DateTime(timezone=True), nullable=False),
        sa.Column("gpu_percent", sa.Float(), nullable=True))
    op.create_index("ix_factory_worker_heartbeats_last_seen", "factory_worker_heartbeats", ["last_seen"])


def downgrade():
    op.drop_table("factory_worker_heartbeats")
