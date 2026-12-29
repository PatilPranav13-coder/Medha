"""Explicit, user-directed memory capture and deterministic consolidation.

Only messages that begin with an unambiguous remember request are captured.
No background transcript mining or external embedding/provider transfer occurs.
"""
from __future__ import annotations

import re

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.gateway.security import redact
from app.models import Memory, utc_now


_REMEMBER = re.compile(r"^\s*(?:please[,\s]+)?remember\b", re.IGNORECASE)
_PREFERENCE = re.compile(
    r"^(?:i\s+)?(?:prefer|like|love|want|always\s+prefer)\s+(?P<value>.+)$",
    re.IGNORECASE,
)
_PROJECT = re.compile(
    r"^(?:i\s+am\s+working\s+on|i\x27m\s+working\s+on|my\s+project\s+is)\s+(?P<value>.+)$",
    re.IGNORECASE,
)
_PREFERENCE_DOMAIN = re.compile(r"\bfor\s+(?P<domain>.+)$", re.IGNORECASE)
_FACT_SUBJECT = re.compile(r"^(?:my|our)\s+(?P<subject>[a-z0-9 _-]{2,60}?)\s+(?:is|are|was|were)\s+.+$", re.IGNORECASE)
_SENSITIVE = re.compile(
    r"\b(?:password|passcode|otp|one[- ]time code|api ?key|secret key|private key|access token|auth token|"
    r"medical diagnosis|medication|my disease|bank account|credit card number|"
    r"social security|aadhaar number|passport number)\b",
    re.IGNORECASE,
)


def is_memory_instruction(message: str) -> bool:
    # Intent must stay private even if the command fails validation.
    return _REMEMBER.match(message) is not None


def sensitive_value(text: str) -> bool:
    # Normalize separators only for detection. Preserve the actual units,
    # punctuation and identifiers in a permitted engineering note.
    normalized = re.sub(r"[\s_-]+", " ", text)
    return bool(_SENSITIVE.search(normalized) or redact(text) != text)


def memory_fact(message: str) -> str | None:
    match = _REMEMBER.match(message)
    if not match:
        return None
    fact = message[match.end():].strip().lstrip(":,").strip().rstrip(".!?").strip()
    fact = re.sub(r"^that(?:\s+|$)", "", fact, count=1, flags=re.IGNORECASE).strip()
    if not fact or len(fact) > 4000:
        return None
    if sensitive_value(fact):
        return None
    return fact


def capture_explicit_memory(db: Session, user_id: str, project_id: str | None, message: str) -> Memory | None:
    """Capture only an explicit 'remember ...' instruction; replace same-key facts."""
    fact = memory_fact(message)
    if fact is None:
        return None

    preference = _PREFERENCE.match(fact)
    project = _PROJECT.match(fact)
    if preference:
        value = preference.group("value").strip()
        domain = _PREFERENCE_DOMAIN.search(value)
        key = domain.group("domain").strip().casefold() if domain else value.casefold()
        kind, label, importance = "preference", f"Preference: {key[:90]}", 5
    elif project:
        kind, label, value, importance = "project_fact", "Current project", project.group("value").strip(), 4
    else:
        subject = _FACT_SUBJECT.match(fact)
        key = subject.group("subject").strip().casefold() if subject else fact[:80].casefold()
        kind, label, value, importance = "semantic", f"Explicit fact: {key[:90]}", fact, 4

    if not value:
        return None
    existing = db.scalar(
        select(Memory)
        .where(
            Memory.user_id == user_id,
            Memory.project_id.is_(None) if project_id is None else Memory.project_id == project_id,
            Memory.kind == kind,
            Memory.label == label,
        )
        .order_by(Memory.created_at.desc())
        .limit(1)
    )
    if existing:
        # A replacement must never inherit similarity to the old fact if
        # embedding is disabled or the optional indexing call fails.
        existing.embedding = existing.embedding_model = None
        existing.content = value
        existing.importance = importance
        existing.confidence = 1.0
        existing.source = "explicit_user_instruction"
        existing.valid_until = None
        existing.created_at = utc_now()
        db.flush()
        return existing

    memory = Memory(
        user_id=user_id,
        project_id=project_id,
        label=label,
        content=value,
        kind=kind,
        importance=importance,
        confidence=1.0,
        source="explicit_user_instruction",
    )
    db.add(memory)
    db.flush()
    return memory
