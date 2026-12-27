"""Verified references to the project passages cited by completed chat turns."""
from __future__ import annotations

import hashlib
import re
from typing import Any
from urllib.parse import urlencode

from sqlalchemy import RowMapping, Select, and_, select, tuple_
from sqlalchemy.orm import Session

from app.models import Conversation, Document, DocumentChunk, Message, MessageAttachment, Project
from app.services.citation_spans import intact_bindings


class AttachmentMismatch(ValueError):
    """The cited passage can no longer be confirmed. Roll back the whole answer."""


def _evidence(owner_id: str, conversation_id: str) -> Select:
    # Recheck the full chain even for stored receipts. A foreign key establishes
    # existence, but cannot establish that every row still has the same owner.
    return (
        select(
            Message.id.label("message_id"), Message.sources, Message.content.label("answer"),
            Project.id.label("project_id"), Document.id.label("document_id"), Document.filename,
            DocumentChunk.id.label("chunk_id"), DocumentChunk.chunk_index,
            DocumentChunk.page_number, DocumentChunk.content.label("passage"),
        )
        .select_from(Message)
        .join(Conversation, Message.conversation_id == Conversation.id)
        .join(Project, Conversation.project_id == Project.id)
        .join(Document, Document.project_id == Project.id)
        .join(DocumentChunk, DocumentChunk.document_id == Document.id)
        .where(
            Message.role == "assistant", Conversation.id == conversation_id,
            Conversation.user_id == owner_id, Project.user_id == owner_id,
            Document.user_id == owner_id, DocumentChunk.user_id == owner_id,
            DocumentChunk.project_id == Project.id,
        )
    )


def _verified_digest(row: RowMapping, number: int) -> str | None:
    """Only the original message snapshot can establish what the answer cited."""
    if not isinstance(row["sources"], list) or f"[{number}]" not in row["answer"]:
        return None
    matches = [s for s in row["sources"] if isinstance(s, dict) and s.get("n") == number]
    if len(matches) != 1 or type(matches[0]["n"]) is not int:
        return None
    source = matches[0]
    if not intact_bindings(row["answer"], [source]):
        return None
    project, document = row["project_id"], row["document_id"]
    page, chunk = row["page_number"], row["chunk_index"] + 1
    digest = hashlib.sha256(row["passage"].encode("utf-8")).hexdigest()
    expected = {
        "kind": "project file",
        "document_id": document,
        "title": row["filename"] + (f" · page {page}" if page else ""),
        "url": f"/api/projects/{project}/research/citations/{document}/{chunk}",
        "reader_path": "/papers/reader?" + urlencode({
            "project": project, "document": document, "chunk": chunk, "page": page or 1,
        }),
        # number_sources bounds the displayed excerpt. Bind the full text too.
        "snippet": row["passage"][:1200],
        "passage_sha256": digest,
    }
    if all(source.get(key) == value for key, value in expected.items()):
        return digest
    return None


def record_attachments(db: Session, assistant: Message, owner_id: str) -> None:
    """Run after flushing the assistant, in the answer's transaction."""
    positions: dict[int, tuple[str, int]] = {}
    for source in assistant.sources or ():
        if not isinstance(source, dict) or source.get("kind") != "project file" or "document_id" not in source:
            continue
        document, number, url = source["document_id"], source.get("n"), source.get("url")
        part = url.rsplit("/", 1)[-1] if isinstance(url, str) else ""
        if (not isinstance(document, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,36}", document)
                or type(number) is not int or not 1 <= number <= 9999 or number in positions
                or not re.fullmatch(r"[1-9][0-9]{0,8}", part)):
            raise AttachmentMismatch
        positions[number] = (document, int(part) - 1)
    if not positions:
        return

    # Only fetch the cited positions. Lock them through the insert on PostgreSQL
    # so concurrent deletion cannot leave a saved answer without its reference.
    statement = _evidence(owner_id, assistant.conversation_id).where(
        Message.id == assistant.id,
        tuple_(Document.id, DocumentChunk.chunk_index).in_(list(positions.values())),
    ).with_for_update()
    current = {}
    for row in db.execute(statement).mappings():
        position = (row["document_id"], row["chunk_index"])
        if position in current:
            raise AttachmentMismatch
        current[position] = row
    references = []
    for number, position in positions.items():
        row = current.get(position)
        if row is None or not (digest := _verified_digest(row, number)):
            raise AttachmentMismatch
        references.append(MessageAttachment(
            message_id=assistant.id, source_number=number, chunk_id=row["chunk_id"], sha256=digest,
        ))
    db.add_all(references)


def attachment_receipts(db: Session, conversation: Conversation, owner_id: str) -> list[dict[str, Any]]:
    """Resolve at most 100 recent citations without exposing passage text or URLs."""
    statement = (
        _evidence(owner_id, conversation.id)
        .join(MessageAttachment, and_(
            MessageAttachment.message_id == Message.id, MessageAttachment.chunk_id == DocumentChunk.id,
        ))
        .add_columns(MessageAttachment.source_number, MessageAttachment.sha256)
        .order_by(Message.created_at.desc(), Message.id.desc(), MessageAttachment.source_number)
        .limit(100)
    )
    receipts = []
    for row in db.execute(statement).mappings():
        number = row["source_number"]
        if not 1 <= number <= 9999 or _verified_digest(row, number) != row["sha256"]:
            continue
        receipts.append({
            "message_id": row["message_id"], "document_id": row["document_id"], "filename": row["filename"],
            "chunk": row["chunk_index"] + 1, "page": row["page_number"], "source_number": number,
            "sha256": row["sha256"],
        })
    return receipts
