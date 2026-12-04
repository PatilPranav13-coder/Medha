"""Keep personal Free accounts separate from private workspace seats."""
import sqlalchemy as sa
from alembic import op

revision = "0008_public_workspaces"
down_revision = "0007_gateway_and_sessions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Development installs may already have tables from ORM create_all. A historical
    # account has no recorded acceptance of this notice.
    existing = {col["name"] for col in sa.inspect(op.get_bind()).get_columns("users")}
    for column in (sa.Column("plan", sa.String(32), nullable=False, server_default="free"),
                   sa.Column("consent_version", sa.String(64)), sa.Column("consent_at", sa.DateTime(timezone=True))):
        if column.name not in existing:
            op.add_column("users", column)
    op.create_table("workspaces",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("name", sa.String(120), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("seat_limit", sa.Integer, nullable=False),
        sa.CheckConstraint("kind IN ('laboratory','enterprise')"), sa.CheckConstraint("seat_limit > 0"), if_not_exists=True)
    op.create_table("workspace_members",
        sa.Column("workspace_id", sa.String(36), sa.ForeignKey("workspaces.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("role", sa.String(12), nullable=False), sa.CheckConstraint("role IN ('owner','member')"), if_not_exists=True)
    op.create_index("ix_workspace_members_user_id", "workspace_members", ["user_id"], if_not_exists=True)
    op.create_table("workspace_invitations",
        sa.Column("token_hash", sa.String(64), primary_key=True),
        sa.Column("workspace_id", sa.String(36), sa.ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False),
        sa.Column("email", sa.String(320), nullable=False),
        sa.Column("recipient_id", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE")),
        sa.Column("issued_by", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("workspace_id", "email"), if_not_exists=True)
    op.create_index("ix_workspace_invitations_email", "workspace_invitations", ["email"], if_not_exists=True)


def downgrade() -> None:
    op.drop_table("workspace_invitations")
    op.drop_table("workspace_members")
    op.drop_table("workspaces")
    for column in ("consent_at", "consent_version", "plan"):
        op.drop_column("users", column)
