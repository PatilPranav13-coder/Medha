"""One owner-scoped catalogue of project uploads, generated files and reports."""
import asyncio
from typing import Annotated, Literal

from fastapi import APIRouter, Body, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import case, delete, func, literal, select, union_all, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.api.projects import document_view, get_owned_project, persist_document
from app.db import get_db
from app.models import Artifact, Conversation, Document, Message, ProjectPlugin, User
from app.services import library_plugins as plugins
from app.services.library_files import IMAGE_TYPES
from app.workflows.models import ResearchRun

router = APIRouter(prefix="/api/projects/{project_id}/library", tags=["library"])
Db = Annotated[Session, Depends(get_db)]
Account = Annotated[User, Depends(get_current_user)]
PluginBody = Annotated[plugins.ChartInput | plugins.DraftInput | plugins.ImageInput | plugins.SymbolInput, Body(discriminator="plugin")]


@router.get("")
def list_files(project_id: str, db: Db, user: Account, q: str = Query("", max_length=160),
               kind: Literal["all", "image", "document"] = "all",
               origin: Literal["all", "uploaded", "generated"] = "all",
               offset: int = Query(0, ge=0), limit: int = Query(30, ge=1, le=100)):
    get_owned_project(db, project_id, user.id)
    files = select(
        Document.id.label("id"), Document.filename.label("name"), Document.created_at.label("created_at"),
        literal("file").label("record_type"),
        case((Document.extension.in_([*IMAGE_TYPES, ".svg"]), "image"), else_="document").label("kind"),
        func.coalesce(Document.producer, "upload").label("producer"), Document.size_bytes.label("size_bytes"),
        Document.storage_key.is_not(None).label("original_available"), Document.extension.label("extension"),
    ).where(Document.project_id == project_id, Document.user_id == user.id)
    reports = select(Artifact.id, Artifact.name, Artifact.created_at, literal("report"), literal("document"),
                     literal("research"), literal(None), literal(True), literal(".md")).where(
        Artifact.project_id == project_id, Artifact.user_id == user.id, Artifact.kind == "research_report")
    runs = select(ResearchRun.id, ResearchRun.objective, ResearchRun.completed_at, literal("run"), literal("document"),
                  literal("lab"), literal(None), literal(True), literal(".md")).where(
        ResearchRun.project_id == project_id, ResearchRun.user_id == user.id, ResearchRun.status == "completed")
    catalogue = union_all(files, reports, runs).subquery()
    query = select(catalogue)
    if q.strip():
        query = query.where(catalogue.c.name.icontains(q.strip(), autoescape=True))
    if kind != "all":
        query = query.where(catalogue.c.kind == kind)
    if origin != "all":
        uploaded = catalogue.c.producer == "upload"
        query = query.where(uploaded if origin == "uploaded" else ~uploaded)
    rows = db.execute(query.order_by(catalogue.c.created_at.desc(), catalogue.c.record_type, catalogue.c.id)
                      .offset(offset).limit(limit + 1)).mappings().all()
    return {"items": [dict(row) for row in rows[:limit]], "has_more": len(rows) > limit}


@router.get("/plugins")
def list_plugins(project_id: str, db: Db, user: Account):
    get_owned_project(db, project_id, user.id)
    enabled = set(db.scalars(select(ProjectPlugin.plugin_id).where(ProjectPlugin.project_id == project_id)))
    ready = plugins.availability()
    return [{"id": key, "name": name, "enabled": key in enabled, "available": ready[key]}
            for key, name in plugins.PLUGIN_NAMES.items()]


def known_plugin(project_id: str, plugin_id: str, db: Session, user_id: str):
    get_owned_project(db, project_id, user_id)
    if plugin_id not in plugins.PLUGIN_NAMES:
        raise HTTPException(404, "Plugin not found.")


@router.post("/plugins/{plugin_id}", status_code=204)
def enable(project_id: str, plugin_id: str, db: Db, user: Account):
    known_plugin(project_id, plugin_id, db, user.id)
    key = (project_id, plugin_id)
    if db.get(ProjectPlugin, key) is None:
        db.add(ProjectPlugin(project_id=project_id, plugin_id=plugin_id))
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            if db.get(ProjectPlugin, key) is None:
                raise


@router.delete("/plugins/{plugin_id}", status_code=204)
def disable(project_id: str, plugin_id: str, db: Db, user: Account):
    known_plugin(project_id, plugin_id, db, user.id)
    db.execute(delete(ProjectPlugin).where(ProjectPlugin.project_id == project_id, ProjectPlugin.plugin_id == plugin_id))
    db.commit()


@router.post("/symbols/recognize")
def recognize_symbol(project_id: str, body: plugins.SymbolCrop, db: Db, user: Account):
    get_owned_project(db, project_id, user.id)
    if db.get(ProjectPlugin, (project_id, "symbols")) is None:
        raise HTTPException(409, "Enable Flowchart symbols in project plugins first.")
    db.close()
    return {"symbol": plugins.symbol_model().recognize(bytes(body.pixels))}


def saved(db: Session, project_id: str, user_id: str, key: str):
    return db.scalar(select(Document).where(Document.project_id == project_id, Document.user_id == user_id,
                                            Document.library_key == key))


async def save_output(db: Session, project_id: str, user_id: str, key: str, producer: str, title: str,
                      result: plugins.GeneratedFile):
    filename = title if title.lower().endswith(result.extension) else title + result.extension
    row = Document(user_id=user_id, project_id=project_id, filename=filename, extension=result.extension,
                   extracted_text=result.text, size_bytes=len(result.data), producer=producer, library_key=key)
    try:
        return await persist_document(db, row, result.data)
    except IntegrityError:
        duplicate = saved(db, project_id, user_id, key)
        if duplicate is None:
            raise
        return document_view(duplicate)


@router.post("/generate", status_code=201)
async def generate(project_id: str, body: PluginBody, db: Db, user: Account):
    get_owned_project(db, project_id, user.id)
    if db.get(ProjectPlugin, (project_id, body.plugin)) is None:
        raise HTTPException(409, "Enable this plugin for the project first.")
    key = f"{body.plugin}:{body.request_id}"
    previous = saved(db, project_id, user.id, key)
    if previous:
        return document_view(previous)
    user_id = user.id
    db.commit()  # Release the read transaction while waiting for a provider.
    if isinstance(body, plugins.ChartInput):
        result = plugins.chart_file(body)
    elif isinstance(body, plugins.SymbolInput):
        result = await asyncio.to_thread(plugins.symbol_file, body)
    elif isinstance(body, plugins.DraftInput):
        result = await plugins.draft_file(body)
    else:
        result = await plugins.generated_image(body)
    # Recheck and lock the installation until commit if it changed during a long generation.
    locked = db.execute(update(ProjectPlugin).where(ProjectPlugin.project_id == project_id,
                        ProjectPlugin.plugin_id == body.plugin).values(plugin_id=body.plugin))
    if not locked.rowcount:
        raise HTTPException(409, "This plugin was disabled before the output was saved.")
    return await save_output(db, project_id, user_id, key, body.plugin, body.title, result)


class SaveReply(BaseModel):
    title: plugins.Title


@router.post("/replies/{message_id}", status_code=201)
async def save_reply(project_id: str, message_id: str, body: SaveReply, db: Db, user: Account):
    get_owned_project(db, project_id, user.id)
    message = db.scalar(select(Message).join(Conversation).where(
        Message.id == message_id, Message.role == "assistant", Conversation.user_id == user.id,
        (Conversation.project_id == project_id) | Conversation.project_id.is_(None)))
    if not message:
        raise HTTPException(404, "Saved reply not found for this project.")
    key = "chat:" + message.id
    previous = saved(db, project_id, user.id, key)
    if previous:
        return document_view(previous)
    return await save_output(db, project_id, user.id, key, "chat", body.title,
                             plugins.GeneratedFile(".md", message.content.encode(), message.content))
