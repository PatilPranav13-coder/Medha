"""Owner-facing App Developer controls and authenticated delivery."""
import json
from typing import Annotated, Literal
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from sqlalchemy import select
from sqlalchemy.orm import Session, load_only

from app.agent.router import _limit
from app.api.dependencies import get_current_user
from app.api.projects import get_owned_project
from app.core.config import settings
from app.db import get_db
from app.factory import engine
from app.factory.builds import artifact_bytes, source_digest, source_zip
from app.factory.models import FactoryAttempt, FactoryRun
from app.factory.profiles import registry as profiles
from app.factory.specialists import registry
from app.factory.telemetry import run_metrics, worker_status
from app.gateway.profiles import profiles_for
from app.models import User

router = APIRouter(prefix="/api/projects/{project_id}/factory", tags=["App Developer"])
Db = Annotated[Session, Depends(get_db)]
Owner = Annotated[User, Depends(get_current_user)]
Platform = Literal["web", "android", "ios", "macos", "windows"]


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    description: Annotated[str, StringConstraints(strip_whitespace=True, min_length=10, max_length=12000)]
    platforms: list[Platform] = Field(min_length=1, max_length=5)
    web_runtime: Literal["auto", "typescript", "node_server"] = "auto"
    max_parallel: int = Field(default=3, ge=1, le=8)
    token_budget: int = Field(default=32000, ge=1024, le=200000)
    model: str | None = Field(default=None, max_length=120)


class Command(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["approve", "cancel", "retry", "revise", "stop_task", "pause", "resume"]
    task_id: str | None = Field(default=None, max_length=100)
    platforms: list[Platform] | None = Field(default=None, min_length=1, max_length=5)
    instruction: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)] | None = None

    @model_validator(mode="after")
    def required_arguments(self):
        if self.platforms and self.action != "revise":
            raise ValueError("Platform changes require a revision.")
        if self.action == "revise" and not self.instruction:
            raise ValueError("Describe the requested requirement change.")
        if self.action == "stop_task" and not self.task_id:
            raise ValueError("Choose a task to stop.")
        return self


def owned(db: Session, project_id: str, run_id: str, user_id: str, *columns) -> FactoryRun:
    query = select(FactoryRun).where(FactoryRun.id == run_id, FactoryRun.project_id == project_id,
                                     FactoryRun.user_id == user_id)
    if columns:
        query = query.options(load_only(*columns))
    row = db.scalar(query)
    if row is None:
        raise HTTPException(404, "Factory run not found.")
    return row


def downloadable(build: dict, files: dict) -> bool:
    return bool(files and build.get("sha256") and build.get("filename") and build.get("status") == "passed")


def presentation(db: Session, run: FactoryRun) -> dict:
    data = engine.view(db, run)
    checks = dict(data.get("verification") or {})
    checks["builds"] = [dict(build, downloadable=downloadable(build, run.files)) for build in checks.get("builds", [])]
    workers = worker_status(db)
    return {**data, "verification": checks, "workers": workers, "metrics": run_metrics(data, workers)}


@router.get("/catalog")
def catalog(project_id: str, db: Db, user: Owner):
    get_owned_project(db, project_id, user.id)
    return {"enabled": settings.agent_enabled, "roles": registry(), "runtime_profiles": profiles.catalog(), "workers": worker_status(db),
            "models": [{"id": p.id, "model": p.model} for p in profiles_for(db, user.id)]}


@router.get("")
def list_runs(project_id: str, db: Db, user: Owner, offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=100)):
    get_owned_project(db, project_id, user.id)
    query = (select(FactoryRun.id, FactoryRun.description, FactoryRun.status, FactoryRun.platforms, FactoryRun.created_at)
             .where(FactoryRun.project_id == project_id, FactoryRun.user_id == user.id)
             .order_by(FactoryRun.created_at.desc(), FactoryRun.id).offset(offset).limit(limit))
    return db.execute(query).mappings().all()


@router.post("", status_code=201)
def create(project_id: str, body: RunRequest, db: Db, user: Owner):
    return presentation(db, submit(project_id, body, db, user))


def submit(project_id: str, body: RunRequest, db: Db, user: Owner, *, commit: bool = True) -> FactoryRun:
    get_owned_project(db, project_id, user.id)
    _limit(user.id, "write")
    if not settings.agent_enabled:
        raise HTTPException(503, "Enable MEDHA_AGENT_ENABLED and start the App Developer workers on this deployment.")
    if body.model and body.model not in {p.id for p in profiles_for(db, user.id)}:
        raise HTTPException(422, "Select an enabled model profile available to this account.")
    if body.web_runtime != "auto" and "web" not in body.platforms:
        raise HTTPException(422, "The TypeScript runtime requires the web platform.")
    run = engine.create_run(db, project_id, user.id, body.description, list(dict.fromkeys(body.platforms)),
                            body.max_parallel, body.token_budget, body.model, body.web_runtime, commit=commit)
    return run


@router.get("/{run_id}")
def read(project_id: str, run_id: str, db: Db, user: Owner):
    _limit(user.id, "read")
    return presentation(db, owned(db, project_id, run_id, user.id))


@router.post("/{run_id}/control")
def control(project_id: str, run_id: str, body: Command, db: Db, user: Owner):
    run = owned(db, project_id, run_id, user.id)
    _limit(user.id, "control")
    try:
        updated = engine.control(db, run, body.action, task_id=body.task_id, instruction=body.instruction,
                                 platforms=list(dict.fromkeys(body.platforms)) if body.platforms else None)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return presentation(db, updated)


def attachment(content: bytes, filename: str, media: str) -> Response:
    return Response(content, media_type=media, headers={
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename, safe='')}",
        "X-Content-Type-Options": "nosniff", "Cache-Control": "private, no-store",
    })


@router.get("/{run_id}/source")
def source(project_id: str, run_id: str, db: Db, user: Owner):
    _limit(user.id, "read")
    files = owned(db, project_id, run_id, user.id, FactoryRun.files).files
    if not files:
        raise HTTPException(409, "Integrated source is not available yet.")
    try:
        content = source_zip(files)
    except ValueError as exc:
        raise HTTPException(422, "The integrated files do not form a valid source archive.") from exc
    return attachment(content, f"medha-{run_id}-source.zip", "application/zip")


def archived(db: Session, run_id: str, attempt_id: str) -> dict:
    row = db.scalar(select(FactoryAttempt).where(FactoryAttempt.run_id == run_id,
                    FactoryAttempt.id == attempt_id, FactoryAttempt.task_key == "__verify"))
    if not row or not row.result.get("receipt") or not row.result.get("snapshot"):
        raise HTTPException(404, "Build attempt not found.")
    return row.result


@router.get("/{run_id}/attempts/{attempt_id}/source")
def revision_source(project_id: str, run_id: str, attempt_id: str, db: Db, user: Owner):
    _limit(user.id, "read")
    owned(db, project_id, run_id, user.id, FactoryRun.id)
    saved = archived(db, run_id, attempt_id)
    content = source_zip(saved["snapshot"])
    if source_digest(content) != saved["receipt"].get("source_sha256"):
        raise HTTPException(409, "The source snapshot changed.")
    return attachment(content, f"source-{attempt_id}.zip", "application/zip")


def _report(files: dict, receipt: dict, version: str) -> Response:
    """Deliver evidence only for the exact source and never duplicate source in reports."""
    try:
        matches = receipt.get("source_sha256") == source_digest(source_zip(files))
    except ValueError:
        matches = False
    if not matches:
        raise HTTPException(409, "No matching build report is available.")
    builds = [{key: value for key, value in build.items() if key != "outputs"}
              for build in receipt.get("builds", [])]
    public = {**receipt, "builds": builds}
    public.pop("repair_guard", None)
    return attachment(json.dumps(public, indent=2, allow_nan=False).encode(),
                      f"verification-{version}-{receipt['source_sha256'][:12]}.json", "application/json")


@router.get("/{run_id}/report")
def download_report(project_id: str, run_id: str, db: Db, user: Owner):
    _limit(user.id, "read")
    run = owned(db, project_id, run_id, user.id, FactoryRun.files, FactoryRun.verification, FactoryRun.revision)
    return _report(run.files, run.verification, f"{run.id}-r{run.revision}")


@router.get("/{run_id}/attempts/{attempt_id}/report")
def revision_report(project_id: str, run_id: str, attempt_id: str, db: Db, user: Owner):
    _limit(user.id, "read")
    owned(db, project_id, run_id, user.id, FactoryRun.id)
    saved = archived(db, run_id, attempt_id)
    return _report(saved["snapshot"], saved["receipt"], attempt_id)


@router.get("/{run_id}/builds/{platform}")
async def download_build(project_id: str, run_id: str, platform: Platform, db: Db, user: Owner,
                         attempt_id: str | None = Query(None, max_length=36)):
    _limit(user.id, "read")
    owner_id = user.id
    run = owned(db, project_id, run_id, owner_id, FactoryRun.files, FactoryRun.verification)
    files = run.files
    build = next((b for b in run.verification.get("builds", []) if b.get("platform") == platform
                  and downloadable(b, files)), None)
    if attempt_id or (build and build.get("provider") == "profiles"):
        if platform != "web":
            raise HTTPException(404, "No saved build for this platform.")
        saved = archived(db, run_id, attempt_id or build["attempt_id"])
        if attempt_id:
            files = saved["snapshot"]
        current = build
        build = next((b for b in saved["receipt"]["builds"] if b.get("provider") in {"profiles", "local"}
                      and b.get("platform") == "web" and downloadable(b, files)), None)
        if not attempt_id and build and current.get("sha256") != build["sha256"]:
            raise HTTPException(409, "The current build changed.")
    db.close()  # A remote artifact download should not hold a connection to the database.
    if not build:
        raise HTTPException(404, "No verified build is available for this platform.")
    try:
        data = await artifact_bytes(build, files, project_id, owner_id)
    except (ValueError, RuntimeError, OSError) as exc:
        raise HTTPException(502, "The build is unavailable or failed its integrity check.") from exc
    return attachment(data, build["filename"], "application/octet-stream")


@router.get("/{run_id}/attempts/{attempt_id}/patch")
def patch(project_id: str, run_id: str, attempt_id: str, db: Db, user: Owner):
    """Download exactly the recorded workspace snapshot as a new-file patch."""
    _limit(user.id, "read")
    owned(db, project_id, run_id, user.id, FactoryRun.id)
    attempt = db.scalar(select(FactoryAttempt).where(FactoryAttempt.id == attempt_id, FactoryAttempt.run_id == run_id))
    if attempt is None:
        raise HTTPException(404, "Agent attempt not found.")
    files = (attempt.result or {}).get("files", {})
    if not files:
        raise HTTPException(409, "This agent attempt has no saved source files.")
    lines = []
    for path, content in sorted(files.items()):
        lines.extend([f'diff --git "a/{path}" "b/{path}"', "new file mode 100644"])
        if not content:
            continue
        # A diff line ends at LF only. Preserve CRLF, Unicode separators and the
        # missing end-of-file newline so git apply recreates the recorded bytes.
        body = content.removesuffix("\n").split("\n")
        lines.extend(["--- /dev/null", f"+++ b/{path}\t", f"@@ -0,0 +1,{len(body)} @@"])
        lines.extend("+" + line for line in body)
        if not content.endswith("\n"):
            lines.append(r"\ No newline at end of file")
    return attachment(("\n".join(lines) + "\n").encode(), f"workspace-{attempt.id}.patch", "text/x-diff")
