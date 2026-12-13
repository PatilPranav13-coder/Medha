"""Derive receipts from the original owner-checked records, including after a retry."""
from __future__ import annotations

import logging

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.projects import get_owned_project
from app.factory.graph import verification_passed
from app.factory.models import FactoryRun
from app.gateway.models import UsageEntry
from app.intelligence.contracts import Context, Evidence, Options, Plan, Receipt, Usage
from app.intelligence.models import IntelligenceTask
from app.intelligence.understanding import Task
from app.models import Conversation, Message
from app.services.chat_evidence import cited_sources
from app.workflows.models import ResearchRun
from app.workflows.router import _hash

logger = logging.getLogger("medha.intelligence")


def owned(db: Session, task_id: str, user_id: str) -> IntelligenceTask:
    row = db.scalar(select(IntelligenceTask).where(
        IntelligenceTask.id == task_id, IntelligenceTask.user_id == user_id
    ).execution_options(populate_existing=True))
    if row is None:
        raise HTTPException(404, "Task not found.")
    if row.project_id:
        get_owned_project(db, row.project_id, user_id)
    return row


def ledger(db: Session, row: IntelligenceTask) -> Usage:
    ids = [row.id]
    if row.factory_id:
        ids.append(row.factory_id)
    calls = list(db.scalars(select(UsageEntry).where(
        UsageEntry.user_id == row.user_id, UsageEntry.run_id.in_(ids))))
    if not calls:
        return Usage()
    def charged(call: UsageEntry) -> int:
        if call.outcome in {"reserved", "settling"}:
            return 0
        known = (call.input_tokens or 0) + (call.output_tokens or 0)
        return known if call.accounting_quality == "reported" else max(known, call.reserved_tokens)

    return Usage(
        # Factory owns its worker charges. Include only earlier classifier calls
        # here so the same generation is never charged twice in the receipt.
        charged_tokens=sum(charged(c) for c in calls if c.run_id == row.id),
        gateway_calls=len(calls),
        input_tokens=sum(c.input_tokens for c in calls) if all(c.input_tokens is not None for c in calls) else None,
        output_tokens=sum(c.output_tokens for c in calls) if all(c.output_tokens is not None for c in calls) else None,
        estimated_cost_usd=str(sum(c.estimated_cost_usd for c in calls)),
    )


def observe(db: Session, row: IntelligenceTask) -> Receipt:
    options = Options.model_validate(row.options)
    route = Plan.model_validate(row.routing)
    usage = ledger(db, row)
    evidence = Evidence()
    result = Receipt(**route.model_copy(update={"status": row.status, "reason": row.reason}).model_dump(),
        id=row.id, task=Task.model_validate(row.classification), project_id=row.project_id,
        conversation_id=row.conversation_id, run_id=row.factory_id or row.lab_id,
        search_mode=options.search_mode, platforms=options.platforms, tool_id=options.tool_id,
        context=Context.model_validate(row.context_refs), verification=evidence, usage=usage)
    if row.factory_id:
        run = db.scalar(select(FactoryRun).where(FactoryRun.id == row.factory_id,
            FactoryRun.user_id == row.user_id, FactoryRun.project_id == row.project_id))
        if not run:
            raise HTTPException(404, "Build not found.")
        result.status = {"planning": "running", "verifying": "running"}.get(run.status, run.status)
        evidence.kind, evidence.run_state = "build", run.status
        usage.charged_tokens = (usage.charged_tokens or 0) + run.tokens_used
        if run.verification:
            evidence.checks = len(run.verification.get("checks") or [])
            evidence.passed = verification_passed(run.verification, run.platforms)
            usage.tools.append("build_verification")
        if run.status == "completed" and evidence.passed is not True:
            result.status, result.reason = "failed", "missing_build_evidence"
    elif row.lab_id:
        lab = db.scalar(select(ResearchRun).where(ResearchRun.id == row.lab_id,
            ResearchRun.user_id == row.user_id, ResearchRun.project_id == row.project_id))
        if not lab:
            raise HTTPException(404, "Calculation not found.")
        result.status = {"pending_review": "awaiting_approval", "approved": "queued"}.get(lab.status, lab.status)
        evidence.kind, evidence.run_state = "lab", lab.status
        evidence.input_hash, evidence.result_hash = lab.input_hash, lab.result_hash
        if lab.status in {"completed", "failed"}:
            usage.tools.append(lab.tool_id)
            evidence.passed = bool(lab.result and lab.result_hash == _hash(lab.result)
                                   and lab.result.get("verification", {}).get("passed") is True)
            if not evidence.passed:
                result.status, result.reason = "failed", "missing_calculation_evidence"
    elif row.message_id:
        message = db.scalar(select(Message).join(Conversation).where(
            Message.id == row.message_id, Message.conversation_id == row.conversation_id,
            Message.role == "assistant", Conversation.user_id == row.user_id,
            Conversation.project_id == row.project_id))
        if not message:
            raise HTTPException(404, "Message not found.")
        result.answer = message.content
        result.provider = message.model_provider
        if not usage.gateway_calls:
            usage.input_tokens, usage.output_tokens = message.input_tokens, message.output_tokens
        evidence.kind = "safety" if message.model_provider == "safety" else "message"
        evidence.message_id = message.id
        if route.workflow == "research" or message.sources or message.model_provider == "extractive":
            evidence.kind = "citations"
            sources = cited_sources(message.content, message.sources)
            evidence.source_numbers = [s["n"] for s in sources]
            evidence.passed = bool(sources)
            usage.tools = sorted({s.get("kind", "retrieval") for s in sources})
            if not sources:
                result.reason = "insufficient_evidence"
    return Receipt.model_validate(result.model_dump())


def record(result: Receipt) -> Receipt:
    # Logs contain no prompts, evidence, user identifiers or provider responses.
    logger.info("workflow=%s status=%s evidence=%s", result.workflow, result.status, result.verification.kind)
    return result
