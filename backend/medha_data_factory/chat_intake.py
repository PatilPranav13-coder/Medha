"""Local-only review of consented chat contributions on the application database."""
import sys

from app.db import SessionLocal
from app.models import ChatPoolCandidate
from app.services.chat_pool import pending
from app.services.memory_capture import is_memory_instruction


def review_queue(after: str, limit: int, read: str | None) -> dict:
    if not 1 <= limit <= 100:
        raise ValueError("Use a limit between 1 and 100.")
    query = pending()
    with SessionLocal() as db:
        if read:
            if not sys.stdout.isatty():
                raise PermissionError("Read a prompt in a private interactive terminal.")
            row = db.execute(query.where(ChatPoolCandidate.message_id == read)).one_or_none()
            # A historical queue entry may predate private memory handling.
            if row is None or is_memory_instruction(row.content):
                raise ValueError("This candidate is no longer available.")
            return {"stage": "pending_review", "message_id": read, "consent_version": row.consent_version,
                    "prompt": row.content}
        columns = (ChatPoolCandidate.message_id, ChatPoolCandidate.consent_version, ChatPoolCandidate.contributed_at)
        rows = db.execute(query.with_only_columns(*columns, maintain_column_froms=True)
                          .where(ChatPoolCandidate.message_id > after)
                          .order_by(ChatPoolCandidate.message_id).limit(limit))
        return {"stage": "pending_review", "candidates": [
            {"message_id": row.message_id, "consent_version": row.consent_version,
             "contributed_at": row.contributed_at.isoformat()} for row in rows]}
