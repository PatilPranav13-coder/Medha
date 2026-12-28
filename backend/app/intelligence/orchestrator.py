"""Owner-confirmed request pipeline. No provider or worker is called on preview."""
from __future__ import annotations

import asyncio
import hashlib
import hmac

from fastapi import HTTPException, Request
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.agent.service import clean
from app.api.conversations import memory_request
from app.db import SessionLocal
from app.factory import router as factory
from app.intelligence.context import references
from app.intelligence.contracts import Intake, Options, Plan, Receipt
from app.intelligence.dispatch import submit
from app.intelligence.inference import refine
from app.intelligence.models import IntelligenceTask
from app.intelligence.observation import observe, owned, record
from app.intelligence.planning import select_plan
from app.intelligence.routing import RouteUnavailable
from app.intelligence.understanding import Task, classify
from app.models import User
from app.services.chat_evidence import asks_for_private_record, blocked_public_query, pubmed_topic
from app.services.generation_capacity import wait_for_disconnect
from app.services.memory_capture import is_memory_instruction
from app.workflows import router as lab
from safety.policy import classify_message
from websearch.answer import should_search


def fingerprint(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def understand(prompt: str) -> tuple[Task, bool]:
    safety = classify_message(prompt) is not None
    try:
        # Receipts and model proposals must not copy private commands.
        if safety:
            prompt = "Provide the local safety response."
        elif is_memory_instruction(prompt):
            prompt = "Save a private memory."
        return classify(prompt), safety
    except ValueError:
        raise HTTPException(422, "Please shorten or simplify your task.") from None


async def preview(db: Session, user: User, body: Intake) -> Receipt:
    task, safety = understand(body.prompt)
    options = Options.model_validate(body.model_dump(exclude={"prompt"}))
    remember = not safety and memory_request(db, body.prompt)
    if safety or remember:
        options = Options(project_id=body.project_id)
    elif (
        pubmed_topic(body.prompt) is not None
        or (task.intent in {"chat", "coding", "research"}
            and not asks_for_private_record(body.prompt)
            and should_search(body.prompt, options.search_mode))
    ) and blocked_public_query(db, body.prompt):
        raise HTTPException(422, "Use a public topic without private records or credentials.")
    elif clean(db, [body.prompt, options.inputs]) != [body.prompt, options.inputs]:
        raise HTTPException(422, "Remove credentials before submitting this task.")
    refs = await references(db, user.id, options.project_id, body.prompt, task, safety=safety or remember)
    plan = select_plan(db, user.id, task, options, body.prompt, safety=safety)
    row = IntelligenceTask(user_id=user.id, project_id=options.project_id, prompt_hash=fingerprint(body.prompt),
        classification=task.model_dump(), options=options.model_dump(), context_refs=refs.for_storage(),
        routing=plan.model_dump(), status=plan.status, reason=plan.reason)
    db.add(row)
    db.commit()
    return record(observe(db, row))


def transition(db: Session, user_id: str, task_id: str, state: str, target: str,
               reason: str | None = None) -> bool:
    changed = db.execute(update(IntelligenceTask).where(
        IntelligenceTask.id == task_id, IntelligenceTask.user_id == user_id, IntelligenceTask.status == state,
        IntelligenceTask.factory_id.is_(None), IntelligenceTask.lab_id.is_(None)
    ).values(status=target, reason=reason))
    db.commit()
    return changed.rowcount == 1


async def _watch(owner: str, task_id: str) -> None:
    # A cancellation can arrive on a different connection while a provider is silent.
    while True:
        await asyncio.sleep(0.25)
        with SessionLocal() as check:
            state = check.scalar(select(IntelligenceTask.status).where(
                IntelligenceTask.id == task_id, IntelligenceTask.user_id == owner))
        if state in {None, "cancelled"}:
            return


async def dispatch(db: Session, user: User, task_id: str, prompt: str, request: Request) -> Receipt:
    owner = user.id
    row = owned(db, task_id, owner)
    if not hmac.compare_digest(row.prompt_hash, fingerprint(prompt)):
        raise HTTPException(409, "The request changed. Preview the new task first.")
    if row.status != "planned" or not transition(db, owner, task_id, "planned", "running"):
        raise HTTPException(409, "Only an unclaimed plan can be dispatched.")
    options = Options.model_validate(row.options)
    task, safety = understand(prompt)

    async def pending_disconnect() -> dict:
        # The single receive reader below cancels the entire operation, including
        # a queued turn, rather than racing the generation gate for ASGI messages.
        await asyncio.Future()
        return {"type": "http.disconnect"}

    async def execute() -> None:
        current = select_plan(db, owner, task, options, prompt, safety=safety)
        if current != Plan.model_validate(row.routing) or task.model_dump() != row.classification:
            transition(db, owner, task_id, "running", "blocked", current.reason or "preview_changed")
            return
        classifier = current.classifier_profile
        if classifier:
            try:
                enriched = await refine(db, owner, task_id, classifier, prompt, task)
            except RouteUnavailable as exc:
                transition(db, owner, task_id, "running", "blocked", exc.code)
                return
            except (ValueError, RecursionError):
                transition(db, owner, task_id, "running", "failed", "invalid_task_proposal")
                return
            # Inference has spent part of the daily budget. Refresh any cached
            # policy rows before handing an explicit profile to the worker.
            db.expire_all()
            refreshed = select_plan(db, owner, task, options, prompt, safety=safety)
            if refreshed != current:
                transition(db, owner, task_id, "running", "blocked", refreshed.reason or "preview_changed")
                return
            row.classification = enriched.model_dump()
        await submit(db, row, user, options, current, prompt, pending_disconnect)

    jobs = [asyncio.create_task(execute()), asyncio.create_task(_watch(owner, task_id)),
            asyncio.create_task(wait_for_disconnect(request.receive))]
    failure = "generation_incomplete"
    try:
        done, _ = await asyncio.wait(jobs, return_when=asyncio.FIRST_COMPLETED)
        if jobs[0] in done:
            jobs[0].result()
        else:
            failure = "cancelled"
    except asyncio.CancelledError:
        failure = "cancelled"
        raise
    except HTTPException as exc:
        failure = "workflow_rejected"
        if exc.status_code in {429, 503}:
            raise
    except ValueError:
        failure = "invalid_workflow_input"
    except Exception:
        # No provider text, prompts or SQL parameters may escape to the request log.
        failure = "workflow_error"
    finally:
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        db.rollback()
        if failure == "cancelled":
            transition(db, owner, task_id, "running", "cancelled")
        else:
            transition(db, owner, task_id, "running", "failed", failure)
    return record(observe(db, owned(db, task_id, owner)))


def cancel(db: Session, user: User, task_id: str) -> Receipt:
    owner = user.id
    row = owned(db, task_id, owner)
    if row.factory_id:
        factory.control(row.project_id, row.factory_id, factory.Command(action="cancel"), db, user)
    elif row.lab_id:
        lab.cancel_pending(db, row.project_id, row.lab_id, owner)
    elif row.status != "cancelled" and (row.status not in {"planned", "running"}
                                       or not transition(db, owner, task_id, row.status, "cancelled")):
        raise HTTPException(409, "Task state changed. Refresh to see the outcome.")
    return record(observe(db, owned(db, task_id, owner)))
