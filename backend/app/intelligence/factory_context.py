"""Attach current, reviewed project evidence only to the initial App Developer planner."""
from __future__ import annotations

import hashlib

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent.service import clean
from app.core.config import settings
from app.factory import planning
from app.factory.model_io import call_limits
from app.factory.models import FactoryRun
from app.gateway.models import ModelProfile
from app.gateway.service import estimate_input_tokens
from app.gateway.types import GatewayRequest
from app.intelligence.models import IntelligenceTask
from app.intelligence.records import Candidate, Context, collect, compress
from app.intelligence.routing import RouteUnavailable, select_profile
from app.models import Document, DocumentChunk, Project, User
from app.services.retrieval import passage_fingerprint


def _documents(db: Session, reviewed: Context, run: FactoryRun) -> list[Candidate]:
    results = []
    for ref in reviewed.items:
        if ref.origin != "document" or not ref.chunk or not ref.preview_sha256:
            continue
        # A document position is only usable if it still has one unambiguous match.
        hits = db.execute(select(DocumentChunk.content, Document.filename, DocumentChunk.page_number)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(Document.user_id == run.user_id, Document.project_id == run.project_id,
                   DocumentChunk.user_id == run.user_id, DocumentChunk.project_id == run.project_id,
                   DocumentChunk.document_id == ref.record_id, DocumentChunk.chunk_index == ref.chunk - 1)
            .limit(2)).all()
        if len(hits) != 1 or passage_fingerprint(*hits[0]) != ref.preview_sha256:
            continue
        text, name = clean(db, list(hits[0][:2]))
        results.append(Candidate(ref, text, f"{name} chunk {ref.chunk}"))
    return results


def _capacity(payload: dict, profile: ModelProfile) -> tuple[int, int]:
    messages = planning.planning_messages(payload)
    size = estimate_input_tokens(GatewayRequest(messages))
    schema_size = estimate_input_tokens(GatewayRequest(messages, response_schema=planning.response_schema()))
    charge, output, _ = call_limits(profile, size, schema_size, payload["remaining_tokens"])
    return charge, output


def attach(db: Session, run: FactoryRun, payload: dict) -> None:
    if run.revision != 1 or not run.model:
        return
    task = db.scalar(select(IntelligenceTask).where(
        IntelligenceTask.factory_id == run.id, IntelligenceTask.user_id == run.user_id,
        IntelligenceTask.project_id == run.project_id, IntelligenceTask.status == "queued"))
    if not task or task.prompt_hash != hashlib.sha256(run.description.encode()).hexdigest():
        return
    project = db.scalar(select(Project).where(Project.id == run.project_id, Project.user_id == run.user_id))
    profile = db.get(ModelProfile, run.model)
    if not project or not profile or task.routing.get("model_profile") != profile.id:
        return
    reviewed = Context.model_validate(task.context_refs)
    # Older receipts remain readable. Missing pins cannot authorize new planner input.
    allowed = {(item.origin, item.record_id, item.kind, item.preview_sha256) for item in reviewed.items}
    candidates, conflicts = collect(db, db.get(User, run.user_id), project, run.description, factory=True)
    candidates = [c for c in candidates if (c.ref.origin, c.ref.record_id, c.ref.kind, c.fingerprint()) in allowed]
    candidates += _documents(db, reviewed, run)
    selected = Context(project_id=project.id, stage="selected", conflicts=conflicts)
    # Keep full output capacity. Use the exact gateway estimator, including
    # any enabled schema, so optional context cannot crowd out the plan.
    baseline, reserve = _capacity(payload, profile)
    selected.budget = min(2048, max(0, payload["remaining_tokens"] - baseline - reserve),
                          max(0, profile.context_window - 256 - baseline - reserve))
    used = 0
    memory_left = settings.memory_context_tokens
    for candidate in candidates:
        if reserve <= 0 or used >= selected.budget:
            break
        ref = candidate.ref
        memory = ref.origin not in {"document", "project"}
        if memory and not memory_left:
            continue
        for size in (440, 160, 72):
            excerpt = compress(candidate.text, run.description, size)
            item = {"label": candidate.label, "excerpt": excerpt}
            proposed = [*payload.get("private_evidence", []), item]
            charge, output = _capacity({**payload, "private_evidence": proposed}, profile)
            cost = charge - baseline - used
            if output < reserve or cost + used > selected.budget or (memory and cost > memory_left):
                continue
            payload["private_evidence"] = proposed
            selected.record(ref.model_copy(update={"cost": cost,
                "compressed": ref.compressed or excerpt != candidate.text}))
            used += cost
            if memory:
                memory_left -= cost
            break
    if used:
        # The run can have space while the owner's daily allowance is tight.
        # Keep optional history from making an otherwise affordable plan fail.
        try:
            select_profile(db, run.user_id, "planning", baseline + used, reserve,
                           profile_id=profile.id, run_id=run.id, run_token_limit=run.token_budget,
                           factory=True)
        except RouteUnavailable:
            payload.pop("private_evidence", None)
            selected = Context(project_id=project.id, stage="selected")
    task.context_refs = selected.model_dump()
