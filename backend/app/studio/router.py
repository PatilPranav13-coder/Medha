"""Authenticated template authoring, revision history, and source export."""
from __future__ import annotations

import json
import re
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.db import get_db
from app.models import Artifact, Project, User
from app.studio.service import (MAX_FILE_BYTES, MAX_REVISIONS, append_revision, create_state, encode_state,
                                export_zip, file_hash, revision_at, revision_test_evidence, static_preview, validate_path)
from app.studio.template import FEATURES, TEMPLATE_ID

router = APIRouter(prefix="/api/studio", tags=["studio"])
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class CreateApp(BaseModel):
    name: Name
    brief: Annotated[str, StringConstraints(strip_whitespace=True, min_length=10, max_length=4000)]


class FileEdit(BaseModel):
    path: str = Field(min_length=1, max_length=180)
    content: str = Field(max_length=MAX_FILE_BYTES)
    expected_revision: int = Field(ge=1)


class FileDelete(BaseModel):
    path: str = Field(min_length=1, max_length=180)
    expected_revision: int = Field(ge=1)


class Restore(BaseModel):
    revision: int = Field(ge=1)
    expected_revision: int = Field(ge=1)


def require_project(db: Session, user: User, project_id: str) -> Project:
    project = db.scalar(select(Project).where(Project.id == project_id, Project.user_id == user.id))
    if project is None:
        raise HTTPException(404, "Project not found.")
    return project


def require_app(db: Session, user: User, app_id: str) -> Artifact:
    artifact = db.scalar(select(Artifact).join(Project, Artifact.project_id == Project.id).where(
        Artifact.id == app_id, Artifact.kind == "studio_project", Artifact.user_id == user.id, Project.user_id == user.id))
    if artifact is None:
        raise HTTPException(404, "Studio app not found.")
    return artifact


def view(artifact: Artifact, revision: int | None = None, include_files: bool = True) -> dict[str, Any]:
    state = json.loads(artifact.content)
    try:
        selected = revision_at(state, revision)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    result = {"id": artifact.id, "project_id": artifact.project_id, "name": artifact.name,
              "template": state["template"], "brief": state["brief"], "generation_method": state["generation_method"],
              "revision": selected["revision"], "current_revision": len(state["revisions"]),
              "sha256": selected["sha256"], "updated_at": selected["created_at"], "file_count": len(selected["files"]),
              "execution_status": "not_run", "history": [{key: value for key, value in item.items() if key != "files"}
                                                            for item in state["revisions"]]}
    evidence = revision_test_evidence(state, selected)
    if evidence is not None:
        result["execution_status"] = "tests_passed"
        result["test_evidence"] = evidence
    if include_files:
        result["files"] = [{"path": path, "content": content, "sha256": file_hash(content)}
                           for path, content in sorted(selected["files"].items())]
    return result


def _lock_archive_owner(db: Session, user_id: str) -> None:
    # Share the reproduction publisher's owner lock. Counting first would allow
    # concurrent template imports or edits to spend the same remaining quota.
    locked = db.execute(update(User).where(User.id == user_id).values(id=User.id),
                        execution_options={"synchronize_session": False})
    if locked.rowcount != 1:
        raise HTTPException(404, "Studio owner not found.")


def save_revision(db: Session, artifact: Artifact, state: dict[str, Any], files: dict[str, str],
                  expected: int, change: str) -> dict[str, Any]:
    if expected != len(state["revisions"]):
        raise HTTPException(409, "The app changed in another view. Reload the latest revision before saving.")
    try:
        encoded = encode_state(append_revision(state, files, change))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    _lock_archive_owner(db, artifact.user_id)
    used = db.scalar(select(func.sum(func.length(Artifact.content))).where(
        Artifact.user_id == artifact.user_id, Artifact.kind == "studio_project", Artifact.id != artifact.id)) or 0
    if used + len(encoded.encode("utf-8")) > 10 * 1024 * 1024:
        raise HTTPException(413, "Studio archive quota reached. Export and remove an unused app before saving.")
    # Compare the full prior state atomically: a second writer cannot silently
    # overwrite a revision after this request has read it.
    changed = db.execute(update(Artifact).where(Artifact.id == artifact.id, Artifact.user_id == artifact.user_id,
                                                Artifact.content == artifact.content).values(content=encoded),
                         execution_options={"synchronize_session": False})
    if changed.rowcount != 1:
        db.rollback()
        raise HTTPException(409, "The app changed while saving. Reload the latest revision.")
    db.commit()
    db.refresh(artifact)
    return view(artifact)


@router.get("/templates")
def templates(_user: User = Depends(get_current_user)) -> dict[str, Any]:
    return {"templates": [{"id": TEMPLATE_ID, "name": "Experiment tracker", "features": list(FEATURES),
                            "generation_method": "reviewed_template", "preview": "static_html_css"}],
            "limits": {"max_revisions": MAX_REVISIONS, "max_file_bytes": MAX_FILE_BYTES},
            "notice": "The brief is retained as requirements. This template does not implement arbitrary software requests."}


@router.get("/projects/{project_id}/apps")
def list_apps(project_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    require_project(db, user, project_id)
    artifacts = db.scalars(select(Artifact).where(Artifact.user_id == user.id, Artifact.project_id == project_id,
                                                Artifact.kind == "studio_project").order_by(Artifact.created_at.desc()))
    return [view(artifact, include_files=False) for artifact in artifacts]


@router.post("/projects/{project_id}/apps", status_code=201)
def create_app(project_id: str, body: CreateApp, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    require_project(db, user, project_id)
    _lock_archive_owner(db, user.id)
    count = db.scalar(select(func.count()).select_from(Artifact).where(Artifact.user_id == user.id,
                                                                       Artifact.kind == "studio_project")) or 0
    if count >= 20:
        raise HTTPException(409, "The 20-app Studio limit is reached. Export and remove an unused app first.")
    try:
        content = encode_state(create_state(body.name, body.brief))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    used = db.scalar(select(func.sum(func.length(Artifact.content))).where(
        Artifact.user_id == user.id, Artifact.kind == "studio_project")) or 0
    if used + len(content) > 10 * 1024 * 1024:
        raise HTTPException(413, "Studio archive quota reached. Export and remove an unused app first.")
    artifact = Artifact(user_id=user.id, project_id=project_id, name=body.name, kind="studio_project", content=content)
    db.add(artifact)
    db.commit()
    db.refresh(artifact)
    return view(artifact)


@router.get("/apps/{app_id}")
def get_app(app_id: str, revision: int | None = Query(default=None, ge=1),
            user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return view(require_app(db, user, app_id), revision)


@router.patch("/apps/{app_id}/files")
def edit_file(app_id: str, body: FileEdit, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    artifact = require_app(db, user, app_id)
    state = json.loads(artifact.content)
    try:
        validate_path(body.path)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    files = {**revision_at(state)["files"], body.path: body.content}
    return save_revision(db, artifact, state, files, body.expected_revision, f"Save {body.path}")


@router.post("/apps/{app_id}/delete-file")
def delete_file(app_id: str, body: FileDelete, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    artifact = require_app(db, user, app_id)
    state = json.loads(artifact.content)
    files = dict(revision_at(state)["files"])
    if body.path not in files:
        raise HTTPException(404, "File not found.")
    del files[body.path]
    return save_revision(db, artifact, state, files, body.expected_revision, f"Delete {body.path}")


@router.post("/apps/{app_id}/restore")
def restore(app_id: str, body: Restore, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    artifact = require_app(db, user, app_id)
    state = json.loads(artifact.content)
    try:
        files = dict(revision_at(state, body.revision)["files"])
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return save_revision(db, artifact, state, files, body.expected_revision, f"Restore revision {body.revision}")


@router.get("/apps/{app_id}/export")
def export(app_id: str, revision: int | None = Query(default=None, ge=1),
           user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    artifact = require_app(db, user, app_id)
    try:
        content = export_zip(json.loads(artifact.content), artifact.id, artifact.name, revision)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    slug = re.sub(r"[^a-z0-9]+", "-", artifact.name.lower()).strip("-")[:48] or "studio-app"
    return Response(content, media_type="application/zip", headers={"Content-Disposition": f'attachment; filename="{slug}.zip"'})


@router.get("/apps/{app_id}/preview")
def preview(app_id: str, revision: int | None = Query(default=None, ge=1),
            user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    artifact = require_app(db, user, app_id)
    try:
        selected = revision_at(json.loads(artifact.content), revision)
        return {"html": static_preview(selected["files"]), "revision": selected["revision"], "mode": "static_html_css",
                "notice": "Static layout only. JavaScript, navigation, network, and the backend are disabled in preview."}
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.delete("/apps/{app_id}", status_code=204)
def delete_app(app_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    artifact = require_app(db, user, app_id)
    db.delete(artifact)
    db.commit()
