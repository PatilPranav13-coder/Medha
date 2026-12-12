"""Persist failure counts and lock deadlines across workers and restarts."""
import sqlalchemy as sa
from alembic import op

revision = "0019_login_lockout"
down_revision = "0018_unify_factory_memory"
branch_labels = None
depends_on = None


def upgrade() -> None:
    existing = {col["name"] for col in sa.inspect(op.get_bind()).get_columns("users")}
    for col in (sa.Column("failed_login_count", sa.Integer(), nullable=False, server_default="0"),
                sa.Column("login_locked_until", sa.BigInteger(), nullable=False, server_default="0")):
        if col.name not in existing:
            op.add_column("users", col)


def downgrade() -> None:
    op.drop_column("users", "login_locked_until")
    op.drop_column("users", "failed_login_count")
