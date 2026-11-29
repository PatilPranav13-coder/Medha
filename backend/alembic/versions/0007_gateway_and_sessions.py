"""Track model provenance, revocable sessions and content-free activity events."""
import sqlalchemy as sa
from alembic import op

revision = "0007_gateway_and_sessions"
down_revision = "0006_research_runs"
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()
    conversation_columns = {column["name"] for column in sa.inspect(bind).get_columns("conversations")}
    if "active_generation_id" not in conversation_columns:
        op.add_column("conversations", sa.Column("active_generation_id", sa.String(36), nullable=True))
    columns = {column["name"] for column in sa.inspect(bind).get_columns("messages")}
    for column in (
        sa.Column("model_provider", sa.String(48), nullable=False, server_default=""),
        sa.Column("model_version", sa.String(160), nullable=False, server_default=""),
        sa.Column("latency_ms", sa.Integer(), nullable=True),
    ):
        if column.name not in columns:
            op.add_column("messages", column)
    tables = set(sa.inspect(bind).get_table_names())
    if "audit_events" not in tables:
        op.create_table("audit_events",
            sa.Column("id", sa.String(36), primary_key=True),
            sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
            sa.Column("action", sa.String(100), nullable=False),
            sa.Column("resource_type", sa.String(60), nullable=False),
            sa.Column("resource_id", sa.String(100), nullable=False),
            sa.Column("status_code", sa.Integer(), nullable=False),
            sa.Column("request_id", sa.String(36), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False))
        op.create_index("ix_audit_events_user_id", "audit_events", ["user_id"])
        op.create_index("ix_audit_events_created_at", "audit_events", ["created_at"])
    if "account_sessions" not in tables:
        op.create_table("account_sessions",
            sa.Column("token_digest", sa.String(64), primary_key=True),
            sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
            sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False))
        op.create_index("ix_account_sessions_user_id", "account_sessions", ["user_id"])
        op.create_index("ix_account_sessions_expires_at", "account_sessions", ["expires_at"])


def downgrade():
    with op.batch_alter_table("conversations") as batch:
        batch.drop_column("active_generation_id")
    op.drop_table("account_sessions")
    op.drop_table("audit_events")
    with op.batch_alter_table("messages") as batch:
        for column in ("latency_ms", "model_version", "model_provider"):
            batch.drop_column(column)
