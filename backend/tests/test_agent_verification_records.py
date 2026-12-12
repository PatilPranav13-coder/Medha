"""Persistence integrity and non-vacuous claims from stored verifier evidence."""
from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from app.agent.models import AgentRun, AgentStep
from app.agent.queue import claim_next
from app.agent.schemas import RunCreate
from app.agent.service import content_hash, create_run
from app.agent.verify.models import AgentVerification
from app.agent.verify.records import VerificationRecordError, store_record, summary
from app.agent.verify.types import VERIFIER_VERSION, VerificationContext, VerificationOutcome
from app.models import new_id, utc_now
from app.sandbox.models import SandboxWorkspace
from sqlalchemy import func, select, update
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.schema import CreateTable

from .test_agent_queue import isolated_agent_database
from .test_migrations import migrate

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = {"description": "The submitted value is numeric.", "verifier": "schema_check",
          "arguments": {"schema": {"type": "object"}}}
MODEL = {"description": "List unsupported claims.", "verifier": "consistency_check", "arguments": {}}
PASS = VerificationOutcome("pass", "schema_pass", "The checked value meets the approved schema.",
                           {"schema_hash": content_hash(SCHEMA["arguments"]), "checks": 1})


@pytest.fixture
def database(tmp_path):
    with isolated_agent_database(tmp_path) as factory:
        yield factory


def context_for(db, run):
    workspace = db.get(SandboxWorkspace, run.id)
    candidate = run.checkpoint.get("candidate", "")
    return VerificationContext(candidate, run.user_id, run.id, run.project_id,
        content_hash(run.acceptance_criteria), content_hash(candidate), workspace.revision if workspace else None)


def fixture_run(factory, criteria=None, *, user_id="owner-one", workspace_hash=None):
    with factory() as db:
        run_id = create_run(db, user_id, RunCreate(goal="Check the fixture acceptance criteria.",
            acceptance_criteria=[SCHEMA] if criteria is None else criteria)).id
    claim = claim_next(factory, lease_seconds=300)
    assert claim.run_id == run_id
    with factory() as db:
        run = db.get(AgentRun, run_id)
        step_id = new_id()
        run.checkpoint = {**run.checkpoint, "phase": "verify", "candidate": '{"value": 2}',
                          "criteria_hash": content_hash(run.acceptance_criteria), "active_step_id": step_id}
        db.add(AgentStep(id=step_id, run_id=run.id, sequence=run.next_sequence, type="verification"))
        run.next_sequence += 1
        if workspace_hash is not None:
            db.add(SandboxWorkspace(run_id=run_id, user_id=user_id, revision=workspace_hash))
        db.commit()
        context = context_for(db, run)
        db.expunge(run)
    return run, step_id, context


def save(factory, run, step_id, context, *, outcome=PASS, index=0, round_index=0):
    with factory() as db:
        record = store_record(db, run, step_id, round_index, index, outcome, context)
        db.commit()
        return record.id


def report(factory, run, context, round_index=0):
    with factory() as db:
        return summary(db, run, context, round_index)


def test_verified_label_requires_complete_stored_current_evidence(database):
    run, step, context = fixture_run(database)
    assert report(database, run, context)["status"] == "unverified"
    record_id = save(database, run, step, context)
    result = report(database, run, context)
    assert result["status"] == "verified"
    assert result["scope"] == "approved_acceptance_criteria_only"
    assert result["criteria_hash"] == context.criteria_hash
    assert result["artifact_hash"] == context.artifact_hash
    assert result["checks"] == [{"id": record_id, "name": "schema_check", "version": VERIFIER_VERSION,
        "status": "pass", "code": PASS.code, "summary": PASS.summary, "evidence": PASS.evidence,
        "limitations": [], "assurance": "deterministic", "criterion_index": 0}]


def test_empty_criteria_and_missing_criterion_are_never_vacuously_verified(database):
    empty, _, empty_context = fixture_run(database, [])
    assert report(database, empty, empty_context)["status"] == "unverified"
    run, step, context = fixture_run(database, [SCHEMA, SCHEMA])
    save(database, run, step, context)
    result = report(database, run, context)
    assert result["status"] == "unverified" and len(result["checks"]) == 1
    save(database, run, step, context, index=1)
    assert report(database, run, context)["status"] == "verified"


@pytest.mark.parametrize("workspace_changes,current_status,expected", [
    (False, "pass", "verified"), (True, "pass", "unverified"), (True, "fail", "failed"),
])
def test_distinct_proof_steps_preserve_current_failure_without_accepting_stale_passes(
    database, workspace_changes, current_status, expected,
):
    run, first_step, first_context = fixture_run(database, [SCHEMA, SCHEMA], workspace_hash="a" * 64)
    save(database, run, first_step, first_context)
    with database() as db:
        current = db.get(AgentRun, run.id)
        db.get(AgentStep, first_step).status = "completed"
        db.add(AgentStep(run_id=run.id, sequence=current.next_sequence, type="tool_call", status="completed"))
        second_step = new_id()
        db.add(AgentStep(id=second_step, run_id=run.id, sequence=current.next_sequence + 1, type="verification"))
        current.next_sequence += 2
        current.checkpoint = {**current.checkpoint, "verification_index": 1, "active_step_id": second_step}
        if workspace_changes:
            db.get(SandboxWorkspace, run.id).revision = "b" * 64
        db.commit()
        second_context = context_for(db, current)
    save(database, run, second_step, second_context, index=1, outcome=replace(PASS, status=current_status))
    result = report(database, run, second_context)
    assert result["status"] == expected
    assert len(result["checks"]) == (1 if workspace_changes else 2)
    with database() as db:
        assert set(db.scalars(select(AgentVerification.step_id))) == {first_step, second_step}


def test_missing_sibling_check_cannot_erase_an_intact_current_failure(database):
    run, step, context = fixture_run(database, [SCHEMA, SCHEMA])
    save(database, run, step, context, index=1, outcome=replace(PASS, status="fail", code="schema_fail"))
    result = report(database, run, context)
    assert result["status"] == "failed"
    assert len(result["checks"]) == 1 and result["checks"][0]["status"] == "fail"
    assert any("incomplete" in limitation for limitation in result["limitations"])


@pytest.mark.parametrize("status,expected", [("pass", "verified"), ("fail", "failed"), ("inconclusive", "unverified")])
def test_outcome_aggregation_is_honest_about_failed_or_inconclusive_evidence(database, status, expected):
    run, step, context = fixture_run(database, [SCHEMA, SCHEMA])
    save(database, run, step, context)
    save(database, run, step, context, index=1,
         outcome=replace(PASS, status=status, limitations=("Only the approved fixture is covered.",)))
    result = report(database, run, context)
    assert result["status"] == expected
    assert "Only the approved fixture is covered." in result["limitations"]


def test_model_review_only_cannot_establish_independent_verification(database):
    model_pass = VerificationOutcome("pass", "consistency_pass", "No unsupported claims were identified.",
        {"unsupported_claims": [], "profile_id": "fixture-review"}, assurance="model_review")
    run, step, context = fixture_run(database, [MODEL])
    save(database, run, step, context, outcome=model_pass)
    result = report(database, run, context)
    assert result["status"] == "unverified" and result["checks"][0]["status"] == "pass"
    mixed, mixed_step, mixed_context = fixture_run(database, [SCHEMA, MODEL])
    save(database, mixed, mixed_step, mixed_context)
    save(database, mixed, mixed_step, mixed_context, index=1, outcome=model_pass)
    assert report(database, mixed, mixed_context)["status"] == "verified"


def test_storage_flushes_without_committing_and_rollback_preserves_no_claim(database):
    run, step, context = fixture_run(database)
    with database() as db:
        store_record(db, run, step, 0, 0, PASS, context)
        assert db.scalar(select(func.count()).select_from(AgentVerification)) == 1
        with database() as observer:
            assert observer.scalar(select(func.count()).select_from(AgentVerification)) == 0
        db.rollback()
    assert report(database, run, context)["status"] == "unverified"


def test_identical_retry_is_idempotent_and_changed_result_cannot_overwrite(database):
    run, step, context = fixture_run(database)
    record_id = save(database, run, step, context)
    assert save(database, run, step, context) == record_id
    with pytest.raises(VerificationRecordError, match="verification_record_conflict"):
        save(database, run, step, context, outcome=replace(PASS, status="fail", code="schema_fail"))
    with database() as db:
        assert db.scalar(select(func.count()).select_from(AgentVerification)) == 1
    assert report(database, run, context)["status"] == "verified"


@pytest.mark.parametrize("changes", [
    {"user_id": "owner-two"}, {"run_id": "a-different-run"},
])
def test_owner_and_run_context_confusion_are_rejected(database, changes):
    run, step, context = fixture_run(database)
    foreign_context = replace(context, **changes)
    with database() as db, pytest.raises(VerificationRecordError, match="not_found"):
        store_record(db, run, step, 0, 0, PASS, foreign_context)
    with pytest.raises(VerificationRecordError, match="not_found"):
        report(database, run, foreign_context)


def test_forged_actor_cannot_read_another_owners_records(database):
    run, step, context = fixture_run(database)
    save(database, run, step, context)
    forged = SimpleNamespace(id=run.id, user_id="owner-two", lease_token=run.lease_token)
    with pytest.raises(VerificationRecordError, match="not_found"):
        report(database, forged, replace(context, user_id="owner-two"))


def test_records_and_steps_cannot_be_reused_across_owned_runs(database):
    run, step, context = fixture_run(database)
    record_id = save(database, run, step, context)
    other, other_step, other_context = fixture_run(database)
    assert report(database, other, other_context)["status"] == "unverified"
    with pytest.raises(VerificationRecordError, match="invalid_verification_step"):
        save(database, other, step, other_context)
    with database() as db:
        # A moved row still fails its content/identity digest even on an owned run.
        db.execute(update(AgentVerification).where(AgentVerification.id == record_id)
                   .values(run_id=other.id, step_id=other_step))
        db.commit()
    assert report(database, other, other_context)["status"] == "unverified"


@pytest.mark.parametrize("field,value", [
    ("status", "fail"), ("code", "altered_code"), ("summary", "Altered summary."),
    ("evidence", {"checks": 999}), ("limitations", ["Altered limitation."]), ("assurance", "model_review"),
    ("version", "0.0.0"), ("criteria_hash", "a" * 64), ("artifact_hash", "b" * 64),
    ("candidate_hash", "c" * 64), ("workspace_hash", "d" * 64), ("record_hash", "e" * 64),
    ("criterion_index", 10), ("round_index", 1), ("user_id", "owner-two"), ("id", "tampered-id"),
    ("created_at", utc_now() - timedelta(days=1)),
])
def test_modified_record_cannot_support_a_verified_label(database, field, value):
    run, step, context = fixture_run(database)
    record_id = save(database, run, step, context)
    with database() as db:
        db.execute(update(AgentVerification).where(AgentVerification.id == record_id).values({field: value}))
        db.commit()
    result = report(database, run, context)
    assert result["status"] == "unverified"


@pytest.mark.parametrize("mutation", ["candidate", "criteria", "workspace", "approval"])
def test_stale_artifacts_and_criteria_do_not_inherit_passing_records(database, mutation):
    run, step, context = fixture_run(database, workspace_hash="a" * 64)
    save(database, run, step, context)
    with database() as db:
        current = db.get(AgentRun, run.id)
        if mutation == "candidate":
            current.checkpoint = {**current.checkpoint, "candidate": '{"value": 3}'}
        elif mutation == "criteria":
            current.acceptance_criteria = [{**SCHEMA, "description": "A different approved constraint."}]
            current.checkpoint = {**current.checkpoint, "criteria_hash": content_hash(current.acceptance_criteria)}
        elif mutation == "workspace":
            db.get(SandboxWorkspace, run.id).revision = "b" * 64
        else:
            current.checkpoint = {**current.checkpoint, "criteria_hash": "c" * 64}
        db.commit()
        updated_context = context_for(db, current)
    assert report(database, run, context)["status"] == "unverified"
    assert report(database, run, updated_context)["status"] == "unverified"


@pytest.mark.parametrize("changes", [
    {"candidate_hash": "a" * 64}, {"candidate": "An invented candidate."},
    {"criteria_hash": "b" * 64}, {"workspace_hash": "c" * 64}, {"project_id": "foreign-project"},
])
def test_storage_rejects_context_not_bound_to_the_database_candidate(database, changes):
    run, step, context = fixture_run(database)
    with pytest.raises(VerificationRecordError, match="stale_verification_context"):
        save(database, run, step, replace(context, **changes))


@pytest.mark.parametrize("mutation", ["lease", "expired", "state", "active_step", "step_type", "step_status"])
def test_storage_requires_live_claim_and_started_active_verification_step(database, mutation):
    run, step, context = fixture_run(database)
    with database() as db:
        current = db.get(AgentRun, run.id)
        if mutation == "lease":
            current.lease_token = new_id()
        elif mutation == "expired":
            current.lease_expires_at = utc_now() - timedelta(seconds=1)
        elif mutation == "state":
            current.state = "paused"
        elif mutation == "active_step":
            current.checkpoint = {**current.checkpoint, "active_step_id": "other-step"}
        elif mutation == "step_type":
            db.get(AgentStep, step).type = "model_call"
        else:
            db.get(AgentStep, step).status = "completed"
        db.commit()
    expected = "verification_lease_lost" if mutation in {"lease", "expired", "state"} else "invalid_verification_step"
    with pytest.raises(VerificationRecordError, match=expected):
        save(database, run, step, context)


def test_completed_record_is_still_readable_after_atomic_run_finalization(database):
    run, step, context = fixture_run(database)
    with database() as db:
        store_record(db, run, step, 0, 0, PASS, context)
        current = db.get(AgentRun, run.id)
        current.state = "succeeded"
        current.lease_token = None
        current.checkpoint = {**current.checkpoint, "phase": "complete", "active_step_id": None}
        db.get(AgentStep, step).status = "completed"
        db.commit()
    assert report(database, run, context)["status"] == "verified"


def test_past_failed_round_is_retained_without_poisoning_repaired_current_round(database):
    run, step, context = fixture_run(database)
    save(database, run, step, context, outcome=replace(PASS, status="fail", code="schema_fail"))
    assert report(database, run, context)["status"] == "failed"
    with database() as db:
        current = db.get(AgentRun, run.id)
        next_step = new_id()
        db.get(AgentStep, step).status = "completed"
        db.add(AgentStep(id=next_step, run_id=run.id, sequence=current.next_sequence, type="verification"))
        current.next_sequence += 1
        current.checkpoint = {**current.checkpoint, "repairs": 1, "candidate": '{"value": 4}',
                              "active_step_id": next_step}
        db.commit()
        updated_context = context_for(db, current)
    save(database, run, next_step, updated_context, round_index=1)
    assert report(database, run, updated_context, 1)["status"] == "verified"
    assert report(database, run, context, 0)["status"] == "unverified"
    with database() as db:
        statuses = list(db.scalars(select(AgentVerification.status).order_by(AgentVerification.round_index)))
        assert statuses == ["fail", "pass"]


@pytest.mark.parametrize("index", [-1, True, 1, "0"])
def test_criterion_index_must_identify_an_approved_criterion(database, index):
    run, step, context = fixture_run(database)
    with pytest.raises(VerificationRecordError, match="invalid_verification_criterion"):
        save(database, run, step, context, index=index)


@pytest.mark.parametrize("round_index", [-1, True, 1, 6, "0"])
def test_round_must_be_the_current_bounded_repair_round(database, round_index):
    run, step, context = fixture_run(database)
    with pytest.raises(VerificationRecordError, match="stale_verification_context"):
        save(database, run, step, context, round_index=round_index)


@pytest.mark.parametrize("changes", [
    {"status": "verified"}, {"status": {}}, {"assurance": "model_review"}, {"code": "Unexpected raw error!"},
    {"summary": ""}, {"summary": "x" * 4001}, {"evidence": []}, {"evidence": {"number": float("nan")}},
    {"evidence": {"bytes": b"fixture"}}, {"evidence": {"large": "x" * 65536}},
    {"limitations": ("x" * 2001,)}, {"limitations": ("limit",) * 21},
])
def test_invalid_or_unbounded_outcomes_fail_before_persistence(database, changes):
    run, step, context = fixture_run(database)
    with pytest.raises(VerificationRecordError, match="invalid_verification_outcome"):
        save(database, run, step, context, outcome=replace(PASS, **changes))
    with database() as db:
        assert db.scalar(select(func.count()).select_from(AgentVerification)) == 0


def test_pass_without_evidence_and_forged_model_assurance_are_rejected(database):
    run, step, context = fixture_run(database)
    with pytest.raises(VerificationRecordError, match="verification_evidence_required"):
        save(database, run, step, context, outcome=replace(PASS, evidence={}))
    model, model_step, model_context = fixture_run(database, [MODEL])
    with pytest.raises(VerificationRecordError, match="invalid_verification_outcome"):
        save(database, model, model_step, model_context, outcome=PASS)


def test_secret_content_is_rejected_without_appearing_in_error_or_rows(database, monkeypatch):
    run, step, context = fixture_run(database)
    secret = "fixture-" + uuid4().hex
    monkeypatch.setenv("MEDHA_AI_API_KEY", secret)
    with pytest.raises(VerificationRecordError) as error:
        save(database, run, step, context, outcome=replace(PASS, evidence={"output": secret}))
    assert str(error.value) == "credential_content_rejected"
    assert secret not in str(error.value)
    with database() as db:
        assert db.scalar(select(func.count()).select_from(AgentVerification)) == 0


def test_outcome_evidence_is_copied_before_the_caller_can_mutate_it(database):
    run, step, context = fixture_run(database)
    evidence = {"nested": {"values": [1, 2]}}
    with database() as db:
        row = store_record(db, run, step, 0, 0, replace(PASS, evidence=evidence), context)
        evidence["nested"]["values"].append(3)
        db.commit()
        assert row.evidence == {"nested": {"values": [1, 2]}}
    assert report(database, run, context)["status"] == "verified"


def test_table_compiles_portably_for_postgresql_and_sqlite():
    for dialect in (postgresql.dialect(), sqlite.dialect()):
        ddl = str(CreateTable(AgentVerification.__table__).compile(dialect=dialect))
        assert "uq_agent_verification_criterion" in ddl
        assert "FOREIGN KEY(user_id) REFERENCES users (id) ON DELETE CASCADE" in ddl
        assert "FOREIGN KEY(step_id) REFERENCES agent_steps (id) ON DELETE CASCADE" in ddl


def test_actual_sqlite_migration_has_binding_columns_and_reversible_unique_constraint(tmp_path):
    path = tmp_path / "verification-migration.db"
    migrate(path, "upgrade", "0012_agent_tools")
    migrate(path, "upgrade", "0013_agent_verification")
    with sqlite3.connect(path) as db:
        names = {row[1] for row in db.execute("PRAGMA table_info(agent_verifications)")}
        assert names == set(AgentVerification.__table__.columns.keys())
        definition = db.execute("SELECT sql FROM sqlite_master WHERE name='agent_verifications'").fetchone()[0]
        assert "UNIQUE (run_id, round_index, criterion_index)" in definition
        assert len(db.execute("PRAGMA foreign_key_list(agent_verifications)").fetchall()) == 3
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    migrate(path, "downgrade", "0012_agent_tools")
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT name FROM sqlite_master WHERE name='agent_verifications'").fetchone() is None


@pytest.mark.parametrize("direction,revision,expected", [
    ("upgrade", "0012_agent_tools:0013_agent_verification", "CREATE TABLE agent_verifications"),
    ("downgrade", "0013_agent_verification:0012_agent_tools", "DROP TABLE agent_verifications"),
])
def test_postgresql_migration_sql_compiles_offline_without_a_database(direction, revision, expected):
    environment = {**os.environ, "MEDHA_DATABASE_URL": "postgresql://fixture@localhost/fixture"}
    result = subprocess.run([sys.executable, "-m", "alembic", "-c", str(ROOT / "backend/alembic.ini"),
        direction, revision, "--sql"], cwd=ROOT, env=environment, capture_output=True,
        text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert expected in result.stdout
