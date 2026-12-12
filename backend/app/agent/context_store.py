"""Private, quota-bounded full context content with immutable UTF-8 digests.

The caller owns the transaction. Writes lock the owning run so quota checks and
deduplication compose with an existing fenced worker transaction on both SQLite
and PostgreSQL. Nothing commits, rolls back, or reaches a provider here.
"""
from __future__ import annotations

import hashlib
import re

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.agent.models import AgentContent, AgentRun
from app.agent.service import clean, owned_run


MAX_CONTENT_BYTES = 1024 * 1024
MAX_RUN_CONTENT_BYTES = 8 * 1024 * 1024
MAX_RUN_CONTENT_ENTRIES = 256
MAX_FETCH_CHARACTERS = 8192
MAX_PREVIEW_CHARACTERS = 65_536
_HASH = re.compile(r"[a-f0-9]{64}\Z")
_KIND = re.compile(r"[a-z][a-z0-9_]{0,31}\Z")
_MARKER = "\n[truncated]\n"


def _encoded(content: str) -> bytes:
    if not isinstance(content, str) or "\0" in content:
        # PostgreSQL text cannot contain NUL; use the same boundary on SQLite.
        raise ValueError("invalid_content")
    if len(content) > MAX_CONTENT_BYTES:
        raise ValueError("content_too_large")
    try:
        data = content.encode("utf-8", errors="strict")
    except UnicodeError:
        raise ValueError("invalid_content") from None
    if len(data) > MAX_CONTENT_BYTES:
        raise ValueError("content_too_large")
    return data


def _sanitized(db: Session, content: str) -> tuple[str, bytes, str]:
    _encoded(content)
    safe = clean(db, content)
    data = _encoded(safe)
    return safe, data, hashlib.sha256(data).hexdigest()


def _check_record(row: AgentContent, user_id: str, run_id: str, digest: str) -> bytes:
    if row.user_id != user_id or row.run_id != run_id:
        raise ValueError("not_found")
    try:
        data = _encoded(row.content)
    except ValueError:
        raise ValueError("content_integrity_error") from None
    if row.sha256 != digest or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("content_integrity_error")
    return data


def store_content(db: Session, user_id: str, run_id: str, content: str,
                  kind: str = "tool_result", tainted: bool = True) -> str:
    owned_run(db, user_id, run_id)
    if not isinstance(kind, str) or not _KIND.fullmatch(kind) or clean(db, kind) != kind:
        raise ValueError("invalid_content_kind")
    if type(tainted) is not bool:
        raise ValueError("invalid_taint")
    safe, data, digest = _sanitized(db, content)
    # A no-op row update takes the PostgreSQL row lock / SQLite writer lock. It
    # preserves the worker's version/fencing state and remains held until the
    # caller commits or rolls back the surrounding checkpoint transaction.
    locked = db.execute(update(AgentRun).where(AgentRun.id == run_id, AgentRun.user_id == user_id)
                        .values(version=AgentRun.version), execution_options={"synchronize_session": False})
    if locked.rowcount != 1:
        raise ValueError("not_found")
    existing = db.scalar(select(AgentContent).where(AgentContent.run_id == run_id, AgentContent.sha256 == digest))
    if existing is not None:
        _check_record(existing, user_id, run_id, digest)
        if existing.content != safe:
            raise ValueError("content_integrity_error")
        # A later untrusted occurrence must never reuse a trusted flag, and a
        # trusted occurrence cannot remove an already-established taint.
        existing.tainted = existing.tainted or tainted
        db.flush()
        return digest
    rows = list(db.execute(select(AgentContent.user_id, AgentContent.content)
                           .where(AgentContent.run_id == run_id)))
    if len(rows) >= MAX_RUN_CONTENT_ENTRIES:
        raise ValueError("content_quota_exhausted")
    total = 0
    for owner, previous in rows:
        if owner != user_id:
            raise ValueError("not_found")
        try:
            total += len(_encoded(previous))
        except ValueError:
            raise ValueError("content_integrity_error") from None
    if total + len(data) > MAX_RUN_CONTENT_BYTES:
        raise ValueError("content_quota_exhausted")
    db.add(AgentContent(user_id=user_id, run_id=run_id, sha256=digest,
                        kind=kind, content=safe, tainted=tainted))
    db.flush()
    return digest


def get_content(db: Session, user_id: str, run_id: str, digest: str,
                offset: int = 0, length: int = MAX_FETCH_CHARACTERS) -> dict:
    owned_run(db, user_id, run_id)
    if not isinstance(digest, str) or not _HASH.fullmatch(digest):
        raise ValueError("invalid_content_hash")
    if type(offset) is not int or offset < 0 or offset > MAX_CONTENT_BYTES or type(length) is not int or not 1 <= length <= MAX_FETCH_CHARACTERS:
        raise ValueError("invalid_content_range")
    row = db.scalar(select(AgentContent).where(AgentContent.user_id == user_id,
        AgentContent.run_id == run_id, AgentContent.sha256 == digest))
    if row is None:
        raise ValueError("not_found")
    _check_record(row, user_id, run_id, digest)
    if clean(db, row.content) != row.content:
        # A newly configured credential can make older content sensitive. Do not
        # return it or silently change immutable hashes/character offsets on read.
        raise ValueError("credential_content_rejected")
    total = len(row.content)
    if offset > total:
        raise ValueError("invalid_content_range")
    next_offset = min(total, offset + length)
    return {"text": row.content[offset:next_offset], "offset": offset,
            "total_characters": total, "next_offset": next_offset, "sha256": digest,
            "tainted": bool(row.tainted), "truncated": next_offset < total}


def preview_content(db: Session, user_id: str, run_id: str, content: str,
                    max_chars: int = 4000, *, kind: str = "tool_result", tainted: bool = True) -> dict:
    owned_run(db, user_id, run_id)
    if type(max_chars) is not int or not 16 <= max_chars <= MAX_PREVIEW_CHARACTERS:
        raise ValueError("invalid_preview_bound")
    if type(tainted) is not bool:
        raise ValueError("invalid_taint")
    if not isinstance(kind, str) or not _KIND.fullmatch(kind) or clean(db, kind) != kind:
        raise ValueError("invalid_content_kind")
    safe, _data, digest = _sanitized(db, content)
    truncated = len(safe) > max_chars
    if truncated:
        digest = store_content(db, user_id, run_id, safe, kind, tainted)
        available = max_chars - len(_MARKER)
        head = safe[:(available + 1) // 2]
        tail = safe[-(available // 2):]
        text = head + _MARKER + tail
    else:
        head, tail, text = safe, "", safe
    if not tainted:
        tainted = bool(db.scalar(select(AgentContent.tainted).where(AgentContent.user_id == user_id,
            AgentContent.run_id == run_id, AgentContent.sha256 == digest)))
    return {"text": text, "head": head, "tail": tail, "sha256": digest,
            "truncated": truncated, "tainted": tainted, "total_characters": len(safe)}
