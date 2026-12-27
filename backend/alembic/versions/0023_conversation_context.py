"""Keep rolling summary references and verified project citations with their conversation."""
import sqlalchemy as sa
from alembic import op

revision = "0023_conversation_context"
down_revision = "0022_intelligence"


def upgrade() -> None:
    # Existing replies have no proof that these records were selected.
    op.add_column("messages", sa.Column("summary_used", sa.Boolean(), nullable=False, server_default=sa.false()))
    op.add_column("messages", sa.Column("memory_count", sa.Integer(), nullable=False, server_default=sa.text("0")))
    # Both the recent suffix and older selection use this bounded scan.
    op.create_index("ix_messages_conversation_order", "messages", ["conversation_id", "created_at", "id"])
    # No historical chat content is copied or sent for inference on upgrade.
    op.create_table(
        "conversation_summaries",
        sa.Column("conversation_id", sa.String(36), sa.ForeignKey("conversations.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("since", sa.DateTime(timezone=True)),
        sa.Column("pairs", sa.JSON(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "message_attachments",
        sa.Column("message_id", sa.String(36), sa.ForeignKey("messages.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("source_number", sa.Integer(), primary_key=True),
        sa.Column("chunk_id", sa.String(36), sa.ForeignKey("document_chunks.id", ondelete="CASCADE"), nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
    )
    op.create_index("ix_message_attachments_chunk_id", "message_attachments", ["chunk_id"])


def downgrade() -> None:
    op.drop_table("message_attachments")
    op.drop_table("conversation_summaries")
    op.drop_index("ix_messages_conversation_order", table_name="messages")
    op.drop_column("messages", "memory_count")
    op.drop_column("messages", "summary_used")
