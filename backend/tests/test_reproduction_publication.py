"""Upload -> worker evidence -> private publication; providers/runners are fakes.

Tests use actual source upload, queue, verification records and sandbox receipts.
They never execute model-written source on the host or contact a live model.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import io
import json
import zipfile

import pytest
from sqlalchemy import delete, func, select

from app.agent.models import AgentRun, AgentStep
from app.agent.service import content_hash
from app.agent.verify.models import AgentVerification
from app.db import SessionLocal
from app.gateway.models import UsageEntry
from app.models import Artifact, DocumentChunk
from app.reproduction import service
from app.sandbox.models import SandboxJob, SandboxWorkspace

from .test_reproduction_api import BASE, create, flags as flags, inputs
from .test_reproduction_verifier import complete_reproduction_fixture, enable_worker_fixtures

pytestmark = pytest.mark.usefixtures("flags")


def completed(client, monkeypatch, tmp_path, *, quote=None, target=2, generate_program=False):
    enable_worker_fixtures(monkeypatch)
    body = inputs(client, **({"quote": quote} if quote else {}))
    body["target"]["value"] = target
    created = create(client, body)
    run_id = created["run"]["id"]
    with SessionLocal() as db:
        contract = db.get(AgentRun, run_id).flags["reproduction"]
    gateway, runner = complete_reproduction_fixture(SessionLocal, tmp_path / "workspace", run_id, contract,
                                                    generate_program=generate_program)
    detail = client.get(f"{BASE}/{run_id}")
    assert detail.status_code == 200
    assert detail.json()["run"]["final_report"]["verification"]["status"] == "verified"
    assert detail.json()["result"] is None
    return run_id, body, gateway, runner


@pytest.mark.parametrize("quote", [None, "測定した傾きは 2 m/s です。"])
def test_uploaded_sources_publish_exact_checked_app_plot_report_and_repeatable_bundle(
    signed_in, monkeypatch, tmp_path, quote,
):
    run_id, body, gateway, runner = completed(signed_in, monkeypatch, tmp_path, quote=quote, generate_program=True)
    publication = signed_in.post(f"{BASE}/{run_id}/publish")
    assert publication.status_code == 200, publication.text
    value = publication.json()
    assert value["result"]["metrics"]["slope"] == 2
    assert value["result"]["comparison"]["status"] == "matched"
    assert value["result"]["comparison"]["scope"] == "numeric_agreement_only"
    assert value["result"]["verification"]["status"] == "verified"
    assert len(value["result"]["verification"]["checks"]) == 4
    assert value["result"]["browser_interaction"] == "unverified"
    first = signed_in.get(f"{BASE}/{run_id}/export")
    assert first.status_code == 200 and first.headers["content-type"] == "application/zip"
    assert first.headers["cache-control"] == "no-store"
    report = signed_in.get(f"{BASE}/{run_id}/report")
    assert report.status_code == 200 and "## Recorded verification" in report.text
    with zipfile.ZipFile(io.BytesIO(first.content)) as archive:
        manifest = json.loads(archive.read("reproduction-manifest.json"))
        assert archive.read("report.md").decode() == report.text
        assert "analysis.py" in manifest["tested_files"]
        assert "plot.svg" not in manifest["tested_files"]
        assert manifest["sources"]["paper"]["document_id"] == body["paper_document_id"]
        assert manifest["sources"]["dataset"]["document_id"] == body["dataset_document_id"]
        assert manifest["browser_interaction"] == "unverified"
        assert all(call["identity_source"] == "profile_configuration_at_publication"
                   and call["accounting_quality"] == "fixture" for call in manifest["model_calls"])
        for path, metadata in manifest["files"].items():
            data = archive.read(path)
            assert metadata == {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        unsigned = {key: item for key, item in manifest.items() if key != "manifest_sha256"}
        assert manifest["manifest_sha256"] == content_hash(unsigned)
    studio = signed_in.get(f"/api/studio/apps/{value['studio_app_id']}")
    assert studio.status_code == 200
    assert studio.json()["execution_status"] == "tests_passed"
    assert studio.json()["test_evidence"]["source_sha256"] == studio.json()["sha256"]
    assert studio.json()["test_evidence"]["browser_interaction"] == "unverified"
    with SessionLocal() as db:
        before_jobs = db.scalar(select(func.count()).select_from(SandboxJob))
        archives = list(db.scalars(select(Artifact)))
        assert len(archives) == 2
        assert all(row.content.isascii() for row in archives), "Stored quota byte counts must be exact."
    repeated = signed_in.post(f"{BASE}/{run_id}/publish")
    assert repeated.status_code == 200 and repeated.json()["studio_app_id"] == value["studio_app_id"]
    assert signed_in.get(f"{BASE}/{run_id}/export").content == first.content
    with SessionLocal() as db:
        assert db.scalar(select(func.count()).select_from(Artifact)) == 2
        assert db.scalar(select(func.count()).select_from(SandboxJob)) == before_jobs
    assert len(gateway.calls) == 3 and len(runner.calls) == 2


def test_paper_target_mismatch_is_published_without_forcing_agreement(signed_in, monkeypatch, tmp_path):
    run_id, *_ = completed(signed_in, monkeypatch, tmp_path, target=2.1)
    response = signed_in.post(f"{BASE}/{run_id}/publish")
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["comparison"]["status"] == "different"
    assert result["comparison"]["observed"] == 2
    assert result["comparison"]["target"] == 2.1
    assert result["verification"]["status"] == "verified"


@pytest.mark.parametrize("case", ["proof", "workspace", "read_receipt", "step", "listing", "source", "criteria", "ledger"])
def test_incomplete_changed_or_corrupt_evidence_never_publishes(signed_in, monkeypatch, tmp_path, case):
    run_id, body, *_ = completed(signed_in, monkeypatch, tmp_path)
    with SessionLocal() as db:
        run = db.get(AgentRun, run_id)
        if case == "proof":
            proof = db.scalar(select(AgentVerification).where(AgentVerification.run_id == run_id))
            proof.evidence = {"forged": "passing record altered after completion"}
        elif case == "workspace":
            db.get(SandboxWorkspace, run_id).revision = "0" * 64
        elif case in {"read_receipt", "step", "listing"}:
            operation = "workspace_list" if case == "listing" else "workspace_read"
            index = next(index for index, item in enumerate(run.acceptance_criteria)
                         if item["verifier"] == "code_review_check")
            arguments = {} if case == "listing" else {"path": "analysis.py", "length": 16384}
            key = content_hash({"round": 0, "criterion_index": index, "name": operation, "arguments": arguments})
            checkpoint = deepcopy(run.checkpoint)
            entry = checkpoint["verification_cache"][key]
            job = db.scalar(select(SandboxJob).where(SandboxJob.run_id == run_id,
                                                     SandboxJob.action_id == entry["step_id"]))
            if case == "step":
                db.get(AgentStep, entry["step_id"]).status = "failed"
            elif case == "listing":
                # Even mutually matching cache/job data must have correct file hashes and sizes.
                result = deepcopy(job.result)
                result["files"][0]["bytes"] += 1
                job.result = result
                entry["result"] = result
                run.checkpoint = checkpoint
            else:
                entry["result"]["content"] += "\n"
                run.checkpoint = checkpoint
        elif case == "source":
            db.get(DocumentChunk, body["passage_id"]).content += " Source edited."
        elif case == "criteria":
            run.acceptance_criteria = run.acceptance_criteria[1:]
        else:
            db.execute(delete(UsageEntry).where(UsageEntry.run_id == run_id))
        db.commit()
    response = signed_in.post(f"{BASE}/{run_id}/publish")
    assert response.status_code == 409, response.text
    with SessionLocal() as db:
        assert db.scalar(select(func.count()).select_from(Artifact)) == 0


@pytest.mark.parametrize("case", ["archive", "verification"])
def test_published_downloads_recheck_integrity_and_current_proof(signed_in, monkeypatch, tmp_path, case):
    run_id, *_ = completed(signed_in, monkeypatch, tmp_path)
    assert signed_in.post(f"{BASE}/{run_id}/publish").status_code == 200
    with SessionLocal() as db:
        if case == "archive":
            archive = db.get(Artifact, service._artifact_id(db.get(AgentRun, run_id)))
            archive.content += " "
        else:
            proof = db.scalar(select(AgentVerification).where(AgentVerification.run_id == run_id))
            proof.status = "inconclusive"
        db.commit()
    assert signed_in.get(f"{BASE}/{run_id}/report").status_code == 409
    assert signed_in.get(f"{BASE}/{run_id}/export").status_code == 409
    current = signed_in.get(f"{BASE}/{run_id}")
    if case == "archive":
        assert current.status_code == 409
    else:
        assert current.status_code == 200
        assert current.json()["result"] is None and "publication_error" in current.json()


def test_studio_edits_and_restores_do_not_change_immutable_published_bundle(signed_in, monkeypatch, tmp_path):
    run_id, *_ = completed(signed_in, monkeypatch, tmp_path)
    response = signed_in.post(f"{BASE}/{run_id}/publish")
    assert response.status_code == 200, response.text
    app = response.json()["studio_app_id"]
    before = signed_in.get(f"{BASE}/{run_id}/export").content
    edit = signed_in.patch(f"/api/studio/apps/{app}/files", json={
        "path": "analysis.py", "content": "print('changed')\n", "expected_revision": 1})
    assert edit.status_code == 200 and edit.json()["execution_status"] == "not_run"
    restored = signed_in.post(f"/api/studio/apps/{app}/restore", json={"revision": 1, "expected_revision": 2})
    assert restored.status_code == 200 and restored.json()["execution_status"] == "not_run"
    assert "test_evidence" not in restored.json()
    assert signed_in.get(f"{BASE}/{run_id}/export").content == before


def test_publication_does_not_leave_half_a_studio_archive_on_builder_failure(signed_in, monkeypatch, tmp_path):
    run_id, *_ = completed(signed_in, monkeypatch, tmp_path)

    def unavailable(*_args, **_kwargs):
        raise ValueError("invalid_reproduction_evidence")

    monkeypatch.setattr(service, "imported_state", unavailable)
    response = signed_in.post(f"{BASE}/{run_id}/publish")
    assert response.status_code == 409
    with SessionLocal() as db:
        assert db.scalar(select(func.count()).select_from(Artifact)) == 0
        assert "reproduction_archive_sha256" not in db.get(AgentRun, run_id).flags
