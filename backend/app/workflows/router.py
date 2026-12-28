from __future__ import annotations

import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from pydantic import ValidationError
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.api.projects import get_owned_project
from app.db import get_db
from app.models import Document, User
from app.workflows import registry as tools
from app.workflows.models import ResearchRun
from app.workflows.schemas import Approval, RunCreate, RunView

router = APIRouter(prefix="/api/projects/{project_id}/runs", tags=["computational research"])
catalog_router = APIRouter(tags=["computational research"])
Db = Annotated[Session, Depends(get_db)]
CurrentUser = Annotated[User, Depends(get_current_user)]


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _event(action: str) -> dict[str, str]:
    # Persist status transitions, never input data or exception strings in logs.
    return {"action": action, "at": _now().isoformat()}


def _steps(status: str) -> list[dict]:
    return [
        {"id": "review", "label": "Review and approve the frozen inputs", "depends_on": [],
         "status": "pending" if status == "pending_review" else "completed"},
        {"id": "compute", "label": "Run the registered calculation", "depends_on": ["review"],
         "status": {"running": "running", "completed": "completed", "failed": "failed"}.get(status, "pending")},
        {"id": "verify", "label": "Inspect reference or numerical checks", "depends_on": ["compute"],
         "status": "completed" if status == "completed" else "skipped" if status == "failed" else "pending"},
        {"id": "record", "label": "Record outputs and reproducibility hashes", "depends_on": ["verify"],
         "status": "completed" if status in {"completed", "failed"} else "pending"},
    ]


def _envelope(run: ResearchRun) -> dict:
    return {"objective": run.objective, "hypothesis": run.hypothesis, "protocol": run.protocol,
            "variables": run.variables, "assumptions": run.assumptions, "tool_id": run.tool_id,
            "tool_version": run.tool_version, "tool_source_hash": run.tool_source_hash,
            "inputs": run.inputs, "source": run.source}


def _owned(db: Session, project_id: str, run_id: str, user_id: str) -> ResearchRun:
    get_owned_project(db, project_id, user_id)
    row = db.scalar(select(ResearchRun).where(ResearchRun.id == run_id, ResearchRun.project_id == project_id,
                                            ResearchRun.user_id == user_id))
    if row is None:
        raise HTTPException(404, "Research run not found.")
    return row


def _validate(tool_id: str, inputs: dict) -> dict:
    try:
        return tools.normalise_inputs(tool_id, inputs)
    except ValidationError as exc:
        messages = [f"{'.'.join(str(part) for part in issue['loc'])}: {issue['msg']}"
                    for issue in exc.errors(include_input=False, include_url=False)]
        raise HTTPException(422, "; ".join(messages)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def _create(db: Session, project_id: str, user_id: str, body: RunCreate, *,
            source: dict | None = None, parent_run_id: str | None = None, commit: bool = True) -> ResearchRun:
    get_owned_project(db, project_id, user_id)
    count = db.scalar(select(func.count()).select_from(ResearchRun).where(ResearchRun.project_id == project_id))
    if count is not None and count >= 200:
        raise HTTPException(409, "This project has reached the current limit of 200 research runs.")
    inputs = dict(body.inputs)
    provenance = source or {}
    if body.document_id:
        if body.tool_id not in {"csv_summary", "linear_regression"} or "csv_text" in inputs:
            raise HTTPException(422, "Select one CSV document or supply CSV text, not both.")
        document = db.scalar(select(Document).where(Document.id == body.document_id,
            Document.project_id == project_id, Document.user_id == user_id))
        if document is None:
            raise HTTPException(404, "Dataset not found in this project.")
        if document.extension != ".csv":
            raise HTTPException(422, "This tool requires a CSV document.")
        inputs["csv_text"] = document.extracted_text
        provenance = {"document_id": document.id, "filename": document.filename,
                      "text_sha256": hashlib.sha256(document.extracted_text.encode("utf-8")).hexdigest(),
                      "snapshot": "Extracted UTF-8 CSV text frozen at run creation; later document edits do not alter the run."}
    normalised = _validate(body.tool_id, inputs)
    run = ResearchRun(project_id=project_id, user_id=user_id, parent_run_id=parent_run_id,
        objective=body.objective, hypothesis=body.hypothesis.strip(), protocol=body.protocol.strip(),
        variables=body.variables, assumptions=body.assumptions, tool_id=body.tool_id,
        tool_version=tools.VERSION, tool_source_hash=tools.source_hash(body.tool_id), inputs=normalised, source=provenance,
        status="pending_review", evidence_level="proposed", steps=_steps("pending_review"),
        events=[_event("created")])
    run.input_hash = _hash(_envelope(run))
    db.add(run)
    if commit:
        db.commit()
        db.refresh(run)
    else:
        db.flush()
    return run


def cancel_pending(db: Session, project_id: str, run_id: str, user_id: str) -> None:
    """Only revoke a proposed calculation before a worker has claimed it."""
    row = _owned(db, project_id, run_id, user_id)
    changed = db.execute(update(ResearchRun).where(
        ResearchRun.id == row.id, ResearchRun.status.in_(("pending_review", "approved"))
    ).values(status="cancelled", events=[*row.events, _event("cancelled")]))
    if changed.rowcount != 1:
        raise HTTPException(409, "The calculation has already started or finished.")
    db.commit()


@catalog_router.get("/api/tools")
def catalogue(_user: CurrentUser) -> dict:
    return {"tools": [{**item, "input_schema": tools.SCHEMAS[item["id"]].model_json_schema()} for item in tools.CATALOG], "execution": "Bounded, reviewed deterministic functions in the application process.",
            "arbitrary_code_execution": False,
            "limits": {"csv_characters": 150000, "csv_rows": 10000, "csv_columns": 32, "runs_per_project": 200},
            "scope": "User-defined computational plans with explicit approval; no autonomous discovery or physical experiment execution."}


@router.get("", response_model=list[RunView])
def list_runs(project_id: str, db: Db, user: CurrentUser) -> list[ResearchRun]:
    get_owned_project(db, project_id, user.id)
    return list(db.scalars(select(ResearchRun).where(ResearchRun.project_id == project_id,
         ResearchRun.user_id == user.id).order_by(ResearchRun.created_at.desc(), ResearchRun.id).limit(200)))


@router.post("", response_model=RunView, status_code=201)
def create_run(project_id: str, body: RunCreate, db: Db, user: CurrentUser) -> ResearchRun:
    return _create(db, project_id, user.id, body)


@router.get("/compare")
def compare_runs(project_id: str, db: Db, user: CurrentUser,
                 left: str = Query(min_length=1, max_length=36),
                 right: str = Query(min_length=1, max_length=36)) -> dict:
    a, b = _owned(db, project_id, left, user.id), _owned(db, project_id, right, user.id)
    if a.status != "completed" or b.status != "completed":
        raise HTTPException(409, "Both runs must be completed before comparing their results.")
    if a.tool_id != b.tool_id:
        raise HTTPException(422, "Compare runs of the same tool so their metrics have the same meaning.")
    a_metrics, b_metrics = ((row.result or {}).get("metrics", {}) for row in (a, b))
    deltas = {key: b_metrics[key] - value for key, value in a_metrics.items()
              if isinstance(value, (int, float)) and not isinstance(value, bool)
              and isinstance(b_metrics.get(key), (int, float)) and not isinstance(b_metrics.get(key), bool)}
    return {"left": a.id, "right": b.id, "tool_id": a.tool_id,
            "same_inputs": a.input_hash == b.input_hash, "same_tool_version": a.tool_source_hash == b.tool_source_hash,
            "identical_results": a.result_hash == b.result_hash, "metric_deltas_right_minus_left": deltas,
            "note": "Equal output hashes establish computational repeatability for these inputs, not scientific validity."}


@router.get("/{run_id}", response_model=RunView)
def read_run(project_id: str, run_id: str, db: Db, user: CurrentUser) -> ResearchRun:
    return _owned(db, project_id, run_id, user.id)


@router.post("/{run_id}/approve", response_model=RunView)
def approve_run(project_id: str, run_id: str, body: Approval, db: Db, user: CurrentUser) -> ResearchRun:
    row = _owned(db, project_id, run_id, user.id)
    if body.input_hash != row.input_hash or _hash(_envelope(row)) != row.input_hash:
        raise HTTPException(409, "Input snapshot changed. Reload and review before approving.")
    if row.status == "approved":
        return row
    if row.status != "pending_review":
        raise HTTPException(409, "Only a pending run can be approved. Replay creates a new reviewable run.")
    changed = db.execute(update(ResearchRun).where(ResearchRun.id == row.id,
        ResearchRun.status == "pending_review").values(status="approved", approved_at=_now(),
            steps=_steps("approved"), events=[*row.events, _event("approved")]))
    db.commit()
    if changed.rowcount != 1:
        raise HTTPException(409, "This run changed. Reload it before continuing.")
    db.refresh(row)
    return row


@router.post("/{run_id}/execute", response_model=RunView)
def execute_run(project_id: str, run_id: str, db: Db, user: CurrentUser) -> ResearchRun:
    row = _owned(db, project_id, run_id, user.id)
    if row.status == "completed":
        return row  # A repeated request cannot execute the same experiment twice.
    if row.status != "approved":
        raise HTTPException(409, "Approve the input snapshot before executing; replay failed runs for a new attempt.")
    if row.tool_source_hash != tools.source_hash(row.tool_id) or row.tool_version != tools.VERSION:
        raise HTTPException(409, "Tool implementation changed. Replay and review the new version before executing.")
    if _hash(_envelope(row)) != row.input_hash:
        raise HTTPException(409, "Input snapshot integrity check failed. This run cannot execute.")
    claimed = db.execute(update(ResearchRun).where(ResearchRun.id == row.id,
        ResearchRun.status == "approved").values(status="running", steps=_steps("running"),
            events=[*row.events, _event("started")]))
    db.commit()
    if claimed.rowcount != 1:
        raise HTTPException(409, "This run has already been claimed. Reload its status.")
    db.refresh(row)
    started = time.perf_counter()
    row.environment = {"python": platform.python_version(), "implementation": platform.python_implementation(),
                       "tool_runtime": "Python standard library; no network or subprocess calls"}
    try:
        result = tools.execute(row.tool_id, row.inputs)
        row.result_hash = _hash(result)
        row.result = result
        row.evidence_level = tools.evidence_level(row.tool_id)
        row.status = "completed" if result.get("verification", {}).get("passed") is True else "failed"
        row.error_code = None if row.status == "completed" else "verification_failed"
    except Exception:
        # Keep payloads and provider/runtime exceptions out of audit logs.
        row.status = "failed"
        row.error_code = "tool_failed"
    row.elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
    row.completed_at = _now()
    row.steps = _steps(row.status)
    row.events = [*row.events, _event(row.status)]
    db.commit()
    db.refresh(row)
    return row


@router.post("/{run_id}/replay", response_model=RunView, status_code=201)
def replay_run(project_id: str, run_id: str, db: Db, user: CurrentUser) -> ResearchRun:
    old = _owned(db, project_id, run_id, user.id)
    return _create(db, project_id, user.id,
        RunCreate(objective=old.objective, hypothesis=old.hypothesis, protocol=old.protocol,
                  variables=old.variables, assumptions=old.assumptions, tool_id=old.tool_id, inputs=old.inputs),
        source=old.source, parent_run_id=old.id)


def _report(row: ResearchRun) -> str:
    payload = RunView.model_validate(row).model_dump(mode="json")
    lines = ["# Nivaru computational research record", "", f"Run: {row.id}",
             f"Status: {row.status}", f"Evidence level: {row.evidence_level}", "", "## Objective", "", row.objective,
             "", "## Hypothesis", "", row.hypothesis or "Not supplied.", "", "## Protocol", "",
             row.protocol or "Use the registered tool on the reviewed frozen inputs.", "", "## Boundaries", "",
             "This record documents a bounded computational workflow. It does not establish a scientific discovery,",
             "physical experiment, certified design, or causal interpretation. Review assumptions and input quality.",
             "", "## Reproducibility", "", f"Tool: {row.tool_id} {row.tool_version}",
             f"Input snapshot SHA-256: {row.input_hash}", f"Tool source SHA-256: {row.tool_source_hash}",
             f"Result SHA-256: {row.result_hash or 'Not computed'}", "", "## Complete machine-readable record", ""]
    serialised = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    # Tilde fences avoid ordinary code snippets in protocol/data fields; choose a
    # length exceeding every run of tildes to preserve a single code block.
    import re
    fence = "~" * max(3, max((len(item) for item in re.findall(r"~+", serialised)), default=2) + 1)
    lines.extend([fence + "json", serialised, fence, ""])
    return "\n".join(lines)


@router.get("/{run_id}/report")
def export_report(project_id: str, run_id: str, db: Db, user: CurrentUser,
                  format: str = Query(default="markdown", pattern="^(markdown|json)$")) -> Response:
    row = _owned(db, project_id, run_id, user.id)
    if format == "json":
        content = json.dumps(RunView.model_validate(row).model_dump(mode="json"), ensure_ascii=False, indent=2, allow_nan=False)
        media, extension = "application/json", "json"
    else:
        content, media, extension = _report(row), "text/markdown", "md"
    return Response(content, media_type=media, headers={"Content-Disposition": f'attachment; filename="medha-run-{row.id}.{extension}"',
                                                       "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})
