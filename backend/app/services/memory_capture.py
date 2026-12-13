"""Explicit, user-directed memory capture and deterministic consolidation.

Only messages that begin with an unambiguous remember request are captured.
No background transcript mining or external embedding/provider transfer occurs.
"""
from __future__ import annotations

import re

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Memory, utc_now


_REMEMBER = re.compile(
    r"^\s*(?:please\s+)?remember\s+(?:that\s+)?(?P<fact>.+?)\s*[.!?]*\s*$",
    re.IGNORECASE | re.DOTALL,
)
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
    r"\b(?:password|passcode|otp|one[- ]time code|api key|secret key|private key|"
    r"medical diagnosis|medication|my disease|bank account|credit card number|"
    r"social security|aadhaar number|passport number)\b",
    re.IGNORECASE,
)


def is_memory_instruction(message: str) -> bool:
    # Rejected facts can contain sensitive data, so search must check intent before capture results.
    return re.match(r"^\s*(?:please[,\s]+)?remember\b", message, re.I) is not None


def capture_explicit_memory(db: Session, user_id: str, project_id: str | None, message: str) -> Memory | None:
    """Capture only an explicit 'remember ...' instruction; replace same-key facts."""
    match = _REMEMBER.match(message)
    if not match:
        return None
    fact = match.group("fact").strip()
    if not fact or len(fact) > 4000 or _SENSITIVE.search(fact):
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
