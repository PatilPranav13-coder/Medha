"""Personal preferences, provider customer mapping and revocable chat intake."""
import sqlalchemy as sa
from alembic import op

revision = "0008_account_settings"
down_revision = "0007_gateway_and_sessions"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("users", sa.Column("display_name", sa.String(80), nullable=False, server_default=""))
    op.add_column("users", sa.Column("response_preferences", sa.Text(), nullable=False, server_default=""))
    op.add_column("users", sa.Column("share_new_messages", sa.Boolean(), nullable=False, server_default=sa.false()))
    op.add_column("users", sa.Column("billing_customer_id", sa.String(128), nullable=True))
    op.add_column("users", sa.Column("billing_checkout_id", sa.String(128), nullable=True))
    op.create_index("ux_users_billing_customer", "users", ["billing_customer_id"], unique=True)
    op.create_table("chat_pool_candidates",
        sa.Column("message_id", sa.String(36), sa.ForeignKey("messages.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("consent_version", sa.String(40), nullable=False),
        sa.Column("contributed_at", sa.DateTime(timezone=True), nullable=False))


def downgrade():
    op.drop_table("chat_pool_candidates")
    op.drop_index("ux_users_billing_customer", table_name="users")
    for column in ("billing_checkout_id", "billing_customer_id", "share_new_messages", "response_preferences", "display_name"):
        op.drop_column("users", column)
