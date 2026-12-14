"""Adapters to existing workflows. The owner must still approve builds and calculations."""
from __future__ import annotations

from fastapi import HTTPException
from sqlalchemy import update
from sqlalchemy.orm import Session
from starlette.types import Receive

from app.api import conversations
from app.factory import router as factory
from app.gateway.models import ModelProfile
from app.intelligence.contracts import Context, Options, Plan
from app.intelligence.inference import RoutedTurn
from app.intelligence.models import IntelligenceTask
from app.intelligence.planning import chat_budget, chat_mode
from app.models import Conversation, Message, User
from app.workflows import router as lab
from app.workflows.schemas import RunCreate


def bind(db: Session, owner: str, task_id: str, **values: object) -> None:
    # Bind in the same transaction as the new job or answer. A concurrent
    # cancellation wins by preventing the transaction from ever committing.
    changed = db.execute(update(IntelligenceTask).where(
        IntelligenceTask.id == task_id, IntelligenceTask.user_id == owner, IntelligenceTask.status == "running"
    ).values(**values))
    if changed.rowcount != 1:
        raise HTTPException(409, "Task is no longer running.")


async def submit(db: Session, row: IntelligenceTask, user: User, options: Options,
                 plan: Plan, prompt: str, receive: Receive) -> None:
    owner, task_id = user.id, row.id
    if plan.workflow == "factory" and row.project_id:
        body = factory.RunRequest(description=prompt, model=plan.model_profile, platforms=options.platforms)
        run = factory.submit(row.project_id, body, db, user, commit=False)
        bind(db, owner, task_id, factory_id=run.id, status="queued")
        db.commit()
        return
    if plan.workflow in {"engineering", "simulation"} and row.project_id and options.tool_id:
        body = RunCreate(objective=prompt, tool_id=options.tool_id, inputs=options.inputs)
        lab_run = lab._create(db, row.project_id, owner, body, commit=False)
        bind(db, owner, task_id, lab_id=lab_run.id, status="awaiting_approval")
        db.commit()
        return
    if plan.workflow not in {"chat", "code", "research"}:
        raise HTTPException(409, "No registered execution environment.")
    mode = chat_mode(plan.workflow)
    adapter = None
    if plan.provider == "gateway":
        profile = db.get(ModelProfile, plan.model_profile)
        if not profile:
            raise HTTPException(409, "Model availability changed.")
        budget = chat_budget(profile.context_window)
        adapter = RoutedTurn(owner, task_id, profile.id, plan.workflow, budget)
    conversation = Conversation(user_id=owner, project_id=row.project_id, mode=mode,
                                title="New conversation", model_name="")
    db.add(conversation)
    db.flush()
    bind(db, owner, task_id, conversation_id=conversation.id)
    db.commit()

    selected = Context(project_id=row.project_id, stage="selected")

    def on_save(tx: Session, message_id: str) -> None:
        message = tx.get(Message, message_id)
        result = selected
        if message.model_provider == "extractive":
            # A fallback can discard a failed synthesis or skip inference.
            # Only its actual cited documents belong on the final receipt.
            result = Context(project_id=selected.project_id, stage="selected")
            for source in message.sources:
                result.document(source)
        bind(tx, owner, task_id, message_id=message_id, status="completed", context_refs=result.model_dump())

    stream = await conversations._start_turn(
        conversation, user, prompt, mode, plan.model_profile, options.search_mode, [], db,
        contribute_to_pool=False, backend=adapter, on_save=on_save,
        extractive_only=plan.provider == "extractive", receipt=selected,
    )
    # Consume the very same generator as SSE. Only the database commit above
    # counts as an answer. Deltas, including in-band error frames, never do.
    events, release = await stream.prepare(receive)
    try:
        async for _ in events:
            pass
    finally:
        try:
            await events.aclose()
        finally:
            await release()
