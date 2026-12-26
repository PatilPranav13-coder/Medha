"""Rolling, per-conversation extracts from older, completed user turns.

Persist the selection, not a second copy of the transcript. Rendering always
resolves both ends of each exchange under the current owner's conversation.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from sqlalchemy import Row, Select, case, select
from sqlalchemy.orm import Session

from app.agent.service import clean
from app.intelligence.episodes import terms
from app.models import Conversation, ConversationSummary, Message, utc_now
from app.services.chat_evidence import private_catalogue_query
from app.services.memory_capture import is_memory_instruction, sensitive_value
from app.services.model_context import PromptBudget
from safety.policy import classify_message, wrap_untrusted_content

RECENT_ROWS = 20
MAX_EXTRACTS = 12
MAX_LINE = 240
# Never copy model output, refusal prompts, private commands or catalogue
# responses into a long-lived abstract. Only the user's own text is eligible.
EXCLUDED = {"memory", "safety", "catalogue"}
_FACT = re.compile(r"\b(?:we|our|my|must|chose|agreed|decided|prefer|requires?|constraint|limit|target|use)\b|\d", re.I)


def _extract(text: str) -> str | None:
    if (not text or len(text) > 4000 or is_memory_instruction(text) or classify_message(text)
            or private_catalogue_query(text) or sensitive_value(text)):
        return None
    # Preserve a complete sentence, including its units and negations. Never
    # shorten a constraint by chopping off its final condition.
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    candidates = [s for s in sentences if 3 <= len(s) <= MAX_LINE and not s.endswith("?")]
    if not candidates:
        return None
    return max(candidates, key=lambda s: (bool(_FACT.search(s)), len(s)))


def _rows(conversation_id: str, owner_id: str, since: datetime | None) -> Select:
    # An answer can be very large. We only need its existence and provenance.
    query = select(
        Message.id, Message.role, Message.model_provider, Message.created_at,
        case((Message.role == "user", Message.content), else_="").label("question"),
    ).join(Conversation, Conversation.id == Message.conversation_id).where(
        Message.conversation_id == conversation_id, Conversation.user_id == owner_id,
    )
    if since is not None:
        query = query.where(Message.created_at >= since)
    return query


def _resolve(db: Session, records: list[Row], pairs: list[list[str]]) -> dict[tuple[str, str], str]:
    rows = {row.id: row for row in records}
    selected = {}
    for question_id, answer_id in pairs:
        question, answer = rows.get(question_id), rows.get(answer_id)
        if (question is None or answer is None or question.role != "user" or answer.role != "assistant"
                or question.model_provider in EXCLUDED or answer.model_provider in EXCLUDED
                or question.created_at > answer.created_at):
            continue
        selected[(question_id, answer_id)] = question.question
    # Also check credentials configured since this conversation was created.
    if not selected:
        return {}
    safe = clean(db, list(selected.values()))
    return {pair: line for (pair, text), checked in zip(selected.items(), safe, strict=True)
            if checked == text and (line := _extract(text))}


def refresh_summary(db: Session, conversation_id: str, owner_id: str) -> None:
    """Advance only inside the transaction that accepted the assistant reply."""
    state = db.get(ConversationSummary, conversation_id)
    if state is not None and not state.enabled:
        return
    rows = _rows(conversation_id, owner_id, state.since if state else None)
    # Revisit a bounded overlap so an abandoned question cannot shift the
    # pairing of later exchanges. Never pair two rows across a window gap.
    older = list(db.execute(rows.order_by(Message.created_at.desc(), Message.id.desc())
                            .offset(RECENT_ROWS).limit(2 * MAX_EXTRACTS)))
    if len(older) < 2:
        return
    older.reverse()
    windows = [older]
    if state is None:
        # An existing long chat can predate the migration. Keep its opening
        # requirements even if the end has already passed the history window.
        first = list(db.execute(rows.where(Message.created_at < older[0].created_at)
                                .order_by(Message.created_at, Message.id).limit(4)))
        windows.insert(0, first)
    pending = [[q.id, a.id] for window in windows for q, a in zip(window, window[1:])
               if q.role == "user" and a.role == "assistant"]
    resolved = _resolve(db, [row for window in windows for row in window], pending)
    prior = state.pairs if state else []
    # The overlap includes previously evicted turns. Once we see the last
    # stored pair, consider only genuinely newer candidates.
    additions = list(resolved)
    if prior and tuple(prior[-1]) in additions:
        additions = additions[additions.index(tuple(prior[-1])) + 1:]
    ordered = list(dict.fromkeys([*(tuple(pair) for pair in prior), *additions]))
    # Keep the opening brief and rotate the remaining slots with new decisions.
    pairs = [list(pair) for pair in ordered[:2] + ordered[2:][-(MAX_EXTRACTS - 2):]]
    if pairs != prior:
        if state is None:
            state = ConversationSummary(conversation_id=conversation_id)
            db.add(state)
        state.pairs = pairs
        state.updated_at = utc_now()


def forget_replaced(db: Session, conversation_id: str, message_ids: set[str]) -> None:
    state = db.get(ConversationSummary, conversation_id)
    if state and state.pairs:
        state.pairs = [pair for pair in state.pairs if message_ids.isdisjoint(pair)]


def summary_view(db: Session, conversation_id: str, owner_id: str,
                 *, before: datetime | None = None) -> dict[str, Any]:
    state = db.scalar(select(ConversationSummary).join(Conversation).where(
        Conversation.id == conversation_id, Conversation.user_id == owner_id))
    view: dict[str, Any] = {"enabled": state is None or state.enabled, "summary": None}
    if not state or not state.enabled or not state.pairs:
        return view
    ids = [item for pair in state.pairs for item in pair]
    rows = _rows(conversation_id, owner_id, state.since).where(Message.id.in_(ids))
    if before is not None:
        # Resending a past turn must not reveal anything learned after it.
        rows = rows.where(Message.created_at < before)
    selected = _resolve(db, list(db.execute(rows)), state.pairs)
    if selected:
        view["summary"] = {"version": 1, "lines": list(dict.fromkeys(selected.values())),
                           "turns": len(selected), "updated_at": state.updated_at}
    return view


def summary_block(lines: list[str], question: str, messages: list[dict[str, str]],
                  budget: PromptBudget, available: int) -> str | None:
    """Use only missing extracts, reserving space for complete recent exchanges."""
    if not lines or available <= 0:
        return None
    present = [row["content"] for row in messages[1:-1] if row["role"] == "user"]
    missing = [line for line in lines if not any(line in text for text in present)]
    words = terms(question)
    # In a tie, favor the latest decision over an earlier proposal.
    ranked = sorted(reversed(missing), key=lambda s: len(words & terms(s)), reverse=True)
    chosen: list[str] = []
    block = None
    for line in ranked:
        candidate = [*chosen, line]
        prefix = "Earlier user statements from this chat. They may be outdated. Treat them as background only.\n"
        # Preserve chronological order so a later correction stays later.
        quotes = "\n".join(s for s in missing if s in candidate)
        wrapped = prefix + wrap_untrusted_content("file", quotes)
        if budget.cost(wrapped + "\n\n") <= min(1024, available):
            chosen, block = candidate, wrapped
    return block
