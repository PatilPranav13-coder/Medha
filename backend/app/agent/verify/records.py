"""Fail-closed persistence and aggregation of version-bound verifier evidence.

The record digest detects stale or accidentally modified records. It is not a
signature against an administrator who controls both database rows and hashes.
These helpers neither execute verifiers nor commit the caller's transaction.
"""
from __future__ import annotations

import json
import math
import re
from datetime import UTC

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent.models import AgentRun, AgentStep
from app.agent.queue import Claim, LostLease, fenced_run
from app.agent.schemas import Criterion
from app.agent.service import canonical, clean, content_hash, owned_run
from app.agent.verify.models import AgentVerification
from app.agent.verify.types import VERIFIER_VERSION, VerificationContext, VerificationOutcome
from app.models import Project, new_id, utc_now
from app.sandbox.models import SandboxWorkspace

SCOPE = "approved_acceptance_criteria_only"
_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")
_HASH = re.compile(r"[a-f0-9]{64}\Z")
_VERIFIERS = frozenset({"tests_pass", "numeric_check", "citation_check", "schema_check",
                        "consistency_check", "code_review_check", "reproduction_check"})
_FIELDS = ("user_id", "run_id", "step_id", "round_index", "criterion_index", "criteria_hash",
           "artifact_hash", "candidate_hash", "workspace_hash", "verifier", "version", "status",
           "assurance", "evidence", "limitations", "summary", "code")


class VerificationRecordError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _integer(value, minimum: int, maximum: int) -> bool:
    return type(value) is int and minimum <= value <= maximum


def _utc(value):
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _scope(db: Session, run: AgentRun, context: VerificationContext) -> AgentRun:
    if context.user_id != run.user_id or context.run_id != run.id:
        raise VerificationRecordError("not_found")
    try:
        current = owned_run(db, run.user_id, run.id)
    except ValueError:
        raise VerificationRecordError("not_found") from None
    if current.project_id and db.scalar(select(Project.id).where(
            Project.id == current.project_id, Project.user_id == current.user_id)) is None:
        raise VerificationRecordError("not_found")
    return current


def _assert_context(db: Session, run: AgentRun, context: VerificationContext, round_index: int) -> None:
    criteria = run.acceptance_criteria
    candidate = run.checkpoint.get("candidate", "")
    try:
        if not isinstance(criteria, list) or len(criteria) > 20:
            raise ValueError()
        for criterion in criteria:
            Criterion.model_validate(criterion)
    except ValueError:
        raise VerificationRecordError("invalid_verification_criteria") from None
    workspace = db.get(SandboxWorkspace, run.id)
    workspace_hash = workspace.revision if workspace else None
    if (not _integer(round_index, 0, 5) or not _integer(run.checkpoint.get("repairs", 0), 0, 5)
            or round_index != run.checkpoint.get("repairs", 0)
            or not _integer(run.bounds.get("max_repairs", 2), 0, 5)
            or round_index > run.bounds.get("max_repairs", 2)
            or context.project_id != run.project_id
            or not isinstance(candidate, str) or context.candidate != candidate
            or context.candidate_hash != content_hash(candidate)
            or context.criteria_hash != content_hash(criteria)
            or run.checkpoint.get("criteria_hash") != context.criteria_hash
            or context.workspace_hash != workspace_hash
            or workspace is not None and workspace.user_id != run.user_id
            or workspace_hash is not None
            and (not isinstance(workspace_hash, str) or not _HASH.fullmatch(workspace_hash))):
        raise VerificationRecordError("stale_verification_context")


def _bounded_evidence(value) -> dict:
    if not isinstance(value, dict):
        raise VerificationRecordError("invalid_verification_outcome")
    pending = [(value, 0)]
    nodes = 0
    while pending:
        current, depth = pending.pop()
        nodes += 1
        if nodes > 8192 or depth > 16:
            raise VerificationRecordError("invalid_verification_outcome")
        if isinstance(current, dict):
            if any(not isinstance(key, str) for key in current):
                raise VerificationRecordError("invalid_verification_outcome")
            pending.extend((item, depth + 1) for item in current.values())
        elif isinstance(current, list):
            pending.extend((item, depth + 1) for item in current)
        elif current is None or isinstance(current, (str, bool, int)):
            continue
        elif isinstance(current, float) and math.isfinite(current):
            continue
        else:
            raise VerificationRecordError("invalid_verification_outcome")
    try:
        encoded = canonical(value)
        if len(encoded.encode()) > 65_536:
            raise VerificationRecordError("invalid_verification_outcome")
        return json.loads(encoded)
    except (ValueError, UnicodeError, RecursionError):
        raise VerificationRecordError("invalid_verification_outcome") from None


def _outcome(value: VerificationOutcome, verifier: str) -> dict:
    expected_assurance = "model_review" if verifier == "consistency_check" else "deterministic"
    if (not isinstance(value, VerificationOutcome) or verifier not in _VERIFIERS
            or not isinstance(value.status, str) or value.status not in {"pass", "fail", "inconclusive"}
            or value.assurance != expected_assurance
            or not isinstance(value.code, str) or not _CODE.fullmatch(value.code)
            or not isinstance(value.summary, str) or not 1 <= len(value.summary) <= 4000
            or not isinstance(value.limitations, (tuple, list)) or len(value.limitations) > 20
            or any(not isinstance(item, str) or not 1 <= len(item) <= 2000 for item in value.limitations)):
        raise VerificationRecordError("invalid_verification_outcome")
    evidence = _bounded_evidence(value.evidence)
    if value.status == "pass" and not evidence:
        raise VerificationRecordError("verification_evidence_required")
    return {"status": value.status, "assurance": value.assurance, "code": value.code,
            "summary": value.summary, "evidence": evidence, "limitations": list(value.limitations)}


def _payload(row: AgentVerification) -> dict:
    return {key: getattr(row, key) for key in _FIELDS}


def _digest(row: AgentVerification) -> str:
    return content_hash({"format": 1, "id": row.id, "created_at": _utc(row.created_at).isoformat(), **_payload(row)})


def _intact(row: AgentVerification) -> bool:
    try:
        return isinstance(row.record_hash, str) and row.record_hash == _digest(row)
    except (TypeError, ValueError, AttributeError, UnicodeError, RecursionError):
        return False


def store_record(db: Session, run: AgentRun, step_id: str, round_index: int, criterion_index: int,
                 outcome: VerificationOutcome, context: VerificationContext) -> AgentVerification:
    """Flush one immutable result under the live run fence; the caller commits."""
    token = run.lease_token
    current = _scope(db, run, context)
    if (not token or current.lease_token != token or current.state != "running"
            or current.lease_expires_at is None or _utc(current.lease_expires_at) <= utc_now()):
        raise VerificationRecordError("verification_lease_lost")
    try:
        current = fenced_run(db, Claim(run.id, token))
    except LostLease:
        raise VerificationRecordError("verification_lease_lost") from None
    if current.lease_expires_at is None or _utc(current.lease_expires_at) <= utc_now():
        raise VerificationRecordError("verification_lease_lost")
    _assert_context(db, current, context, round_index)
    if not _integer(criterion_index, 0, len(current.acceptance_criteria) - 1):
        raise VerificationRecordError("invalid_verification_criterion")
    step = db.get(AgentStep, step_id)
    if (step is None or step.run_id != current.id or step.type != "verification" or step.status != "started"
            or current.checkpoint.get("active_step_id") != step_id):
        raise VerificationRecordError("invalid_verification_step")
    verifier = current.acceptance_criteria[criterion_index]["verifier"]
    safe_outcome = _outcome(outcome, verifier)
    if clean(db, safe_outcome) != safe_outcome:
        raise VerificationRecordError("credential_content_rejected")
    payload = {"user_id": current.user_id, "run_id": current.id, "step_id": step_id,
               "round_index": round_index, "criterion_index": criterion_index,
               "criteria_hash": context.criteria_hash, "candidate_hash": context.candidate_hash,
               "workspace_hash": context.workspace_hash, "artifact_hash": context.artifact_hash,
               "verifier": verifier, "version": VERIFIER_VERSION, **safe_outcome}
    existing = db.scalar(select(AgentVerification).where(AgentVerification.run_id == current.id,
        AgentVerification.round_index == round_index, AgentVerification.criterion_index == criterion_index))
    if existing is not None:
        if not _intact(existing) or _payload(existing) != payload:
            raise VerificationRecordError("verification_record_conflict")
        return existing
    record = AgentVerification(id=new_id(), created_at=utc_now(), **payload)
    record.record_hash = _digest(record)
    db.add(record)
    db.flush()
    return record


def _check(row: AgentVerification) -> dict:
    return {"id": row.id, "name": row.verifier, "version": row.version, "status": row.status,
            "code": row.code, "summary": row.summary, "evidence": row.evidence,
            "limitations": row.limitations, "assurance": row.assurance, "criterion_index": row.criterion_index}


def summary(db: Session, run: AgentRun, context: VerificationContext, round_index: int) -> dict:
    """Only complete, current, intact passing records can establish verification."""
    current = _scope(db, run, context)
    result = {"status": "unverified", "scope": SCOPE, "checks": [], "limitations": [],
              "criteria_hash": context.criteria_hash, "artifact_hash": context.artifact_hash,
              "round_index": round_index}
    try:
        _assert_context(db, current, context, round_index)
    except VerificationRecordError:
        result["limitations"].append(
            "Verification context no longer matches the approved criteria or current artifact.")
        return result
    criteria = current.acceptance_criteria
    if not criteria:
        result["limitations"].append("No approved acceptance criteria have been checked.")
        return result
    records = list(db.scalars(select(AgentVerification).where(AgentVerification.run_id == current.id,
        AgentVerification.user_id == current.user_id, AgentVerification.round_index == round_index)
        .order_by(AgentVerification.criterion_index)))
    invalid = len(records) != len(criteria)
    seen = set()
    for row in records:
        index = row.criterion_index
        if not _integer(index, 0, len(criteria) - 1) or index in seen:
            invalid = True
            continue
        seen.add(index)
        step = db.get(AgentStep, row.step_id)
        if (not _intact(row) or row.verifier != criteria[index]["verifier"] or row.version != VERIFIER_VERSION
                or row.criteria_hash != context.criteria_hash or row.artifact_hash != context.artifact_hash
                or row.candidate_hash != context.candidate_hash or row.workspace_hash != context.workspace_hash
                or step is None or step.run_id != current.id or step.type != "verification"
                or step.status not in {"started", "completed"}):
            invalid = True
            continue
        try:
            _outcome(VerificationOutcome(row.status, row.code, row.summary, row.evidence,
                                         tuple(row.limitations), row.assurance), row.verifier)
        except (VerificationRecordError, TypeError):
            invalid = True
            continue
        result["checks"].append(_check(row))
    # A current, intact disproof remains a disproof even if another required
    # check is missing or describes an older workspace. Incompleteness can only
    # prevent verification; it must not erase an already observed failure.
    if any(check["status"] == "fail" for check in result["checks"]):
        result["status"] = "failed"
    if invalid or len(seen) != len(criteria):
        result["limitations"].append(
            "The current verification records are incomplete, stale, or fail their integrity check.")
        return result
    for row in records:
        result["limitations"].extend(row.limitations)
    result["limitations"] = list(dict.fromkeys(result["limitations"]))
    if any(row.status == "fail" for row in records):
        result["status"] = "failed"
    elif any(row.status != "pass" for row in records):
        result["limitations"].append("At least one approved criterion remains inconclusive.")
    elif not any(row.assurance == "deterministic" for row in records):
        result["limitations"].append("Model review alone cannot establish independently verified results.")
    else:
        result["status"] = "verified"
    return result
