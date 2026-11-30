"""Pure export tests with explicit fake receipts; no generated code is executed.

Execution/verification evidence is checked by the worker integration suites.
Here fixtures exercise the renderer's content binding and presentation boundary.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import xml.etree.ElementTree as ET
import zipfile
from copy import deepcopy
from html.parser import HTMLParser
from types import SimpleNamespace

import pytest
from app.agent.service import content_hash
from app.reproduction.artifacts import EXPORT_PATHS, build_artifacts
from app.reproduction.contracts import build_contract, expected_units, source_binding, text_hash
from app.studio.router import view
from app.studio.service import (
    MAX_PROJECT_BYTES,
    append_revision,
    create_state,
    encode_state,
    export_zip,
    file_hash,
    imported_state,
    revision_at,
    revision_test_evidence,
    source_hash,
)
from app.workflows.tools import execute


def fixture(method="csv_summary", *, target=None, column="value", unit="V", rows=None):
    paper_text = "The paper reports a mean of 3 V in the selected experiment."
    if method == "linear_regression":
        inputs = {"csv_text": "x,y\n1,3\n2,5\n3,7\n4,9\n", "x_column": "x", "y_column": "y"}
        units = {"x_column": "s", "y_column": "m"}
        target = target or {"metric": "slope", "value": 2, "absolute_tolerance": 1e-9}
    else:
        output = io.StringIO()
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow([column])
        writer.writerows([[value] for value in (rows if rows is not None else [1, 3, 5])])
        inputs = {"csv_text": output.getvalue(), "column": column}
        units = {"column": unit}
        target = target or {"metric": "mean", "value": 3, "absolute_tolerance": 1e-9}
    contract = build_contract(
        method=method,
        inputs=inputs,
        input_units=units,
        paper={
            "document_id": "paper-doc",
            "filename": "paper.pdf",
            "sha256": text_hash("original paper"),
            "passage_id": "passage-1",
            "page": 2,
            "passage": paper_text,
            "passage_sha256": text_hash(paper_text),
            "quote": paper_text,
        },
        dataset={
            "document_id": "dataset-doc",
            "filename": "experiment.csv",
            "sha256": text_hash(inputs["csv_text"]),
            "text_sha256": text_hash(inputs["csv_text"]),
        },
        target=target,
    )
    measured = execute(method, inputs)["metrics"]
    result = {
        "schema_version": 1,
        "method": method,
        "source_binding": source_binding(contract),
        "metrics": {name: measured[name] for name in expected_units(contract)},
        "units": expected_units(contract),
        "text": paper_text + " [cite:passage-1] This comparison concerns the selected dataset.",
        "citations": [
            {
                key: contract["paper"][source]
                for key, source in (
                    ("passage_id", "passage_id"),
                    ("quote", "quote"),
                    ("source_sha256", "sha256"),
                    ("passage_sha256", "passage_sha256"),
                )
            }
        ],
        "assumptions": ["Selected measurements use the declared units."],
        "unresolved": ["Experimental validity requires review."],
    }
    # Intentionally non-executable evidence: formatting tests do not pretend to
    # establish the sandbox execution that a real publisher requires.
    files = {
        **contract["seed_files"],
        "analysis.py": "raise RuntimeError('Never run this formatting fixture')\n",
        "result.json": json.dumps(result, ensure_ascii=False),
        "NOTES.md": "",
    }
    return contract, files


def verification_for(contract, files):
    revision = content_hash(files)
    checks = []
    for index, criterion in enumerate(contract["required_criteria"]):
        evidence = {"binding": {"workspace_hash": revision}}
        if criterion["verifier"] == "code_review_check":
            evidence = {
                "job_id": "fixture-job",
                "binding": {"input_sha256": revision, "output_sha256": revision},
                "tests": {"total": 3, "passed": 3, "status": "pass"},
                "lint": {"status": "pass"},
            }
        checks.append(
            {
                "id": f"fixture-check-{index}",
                "name": criterion["verifier"],
                "status": "pass",
                "code": "fixture_pass",
                "version": "1.0.0",
                "criterion_index": index,
                "assurance": "deterministic",
                "summary": "Explicit fake evidence for pure artifact tests.",
                "evidence": evidence,
                "limitations": [],
            }
        )
    return {
        "status": "verified",
        "scope": "approved_acceptance_criteria_only",
        "checks": checks,
        "limitations": [],
        "criteria_hash": content_hash(contract["required_criteria"]),
        "artifact_hash": "a" * 64,
        "round_index": 0,
    }


def build(contract, files, **overrides):
    options = {
        "run_id": "run-fixture",
        "verification": verification_for(contract, files),
        "usage": {"tokens": 450, "cost_usd": "0.0015", "reserved_tokens": 0, "reserved_cost_usd": "0"},
        "model_calls": [
            {
                "profile_id": "fixture-profile",
                "provider": "openai_compat",
                "model": "fixture-model",
                "input_tokens": 300,
                "output_tokens": 150,
                "estimated_cost_usd": "0.0015",
                "outcome": "completed",
                "accounting_quality": "provider",
            }
        ],
    }
    options.update(overrides)
    return build_artifacts(contract, files, **options)


class ParsedHTML(HTMLParser):
    def __init__(self, text):
        super().__init__(convert_charrefs=True)
        self.tags = []
        self.ids = []
        self.script = []
        self.in_script = False
        self.policy = ""
        self.feed(text)

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        self.tags.append((tag, attrs))
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if tag == "script":
            self.in_script = True
        if tag == "meta" and attrs.get("http-equiv") == "Content-Security-Policy":
            self.policy = attrs["content"]

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_script = False

    def handle_data(self, data):
        if self.in_script:
            self.script.append(data)


@pytest.mark.parametrize("method", ["csv_summary", "linear_regression"])
def test_export_is_deterministic_complete_and_bound_to_every_file(method):
    contract, files = fixture(method)
    bundle = build(contract, files)
    assert bundle == build(contract, files)
    assert bundle["result"]["comparison"]["status"] == "matched"
    assert bundle["result"]["browser_interaction"] == "unverified"
    assert bundle["files"]["analysis.py"] == files["analysis.py"]
    manifest = bundle["manifest"]
    assert json.loads(bundle["files"]["reproduction-manifest.json"]) == manifest
    assert manifest["workspace_sha256"] == content_hash(files)
    assert set(manifest["files"]) == set(bundle["files"]) - {"reproduction-manifest.json"}
    assert manifest["manifest_sha256"] == content_hash(
        {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    )
    for name, metadata in manifest["files"].items():
        assert metadata == {"sha256": file_hash(bundle["files"][name]), "bytes": len(bundle["files"][name].encode())}
    assert manifest["sources"]["paper"] == contract["paper"]
    assert manifest["model_calls"][0]["identity_source"] == "profile_configuration_at_publication"
    assert manifest["tested_files"] == {name: file_hash(content) for name, content in files.items()}
    assert sum(len(content.encode()) for content in bundle["files"].values()) <= MAX_PROJECT_BYTES
    assert r"fixture\-model" in bundle["report_markdown"]
    assert "they may have changed since a call" in bundle["report_markdown"]
    assert "Experimental validity requires review" in bundle["report_markdown"]
    assert "Browser interactions are unverified" in bundle["report_markdown"]


def test_paper_disagreement_is_a_measured_difference_not_a_false_reproduction_or_math_failure():
    contract, files = fixture(target={"metric": "mean", "value": 99, "absolute_tolerance": 0.01})
    bundle = build(contract, files)
    comparison = bundle["result"]["comparison"]
    assert comparison == {
        "metric": "mean",
        "observed": 3,
        "target": 99,
        "difference": 96,
        "absolute_tolerance": 0.01,
        "unit": "V",
        "status": "different",
        "scope": "numeric_agreement_only",
        "target_authority": "owner_declared",
    }
    assert bundle["manifest"]["verification"]["status"] == "verified"
    assert "**different**" in bundle["report_markdown"]
    assert "paper reproduced" not in bundle["report_markdown"].lower()
    assert "not a conclusion about scientific truth" in bundle["report_markdown"]


def test_report_plot_and_application_escape_uploaded_and_model_strings():
    attack = '</script><script>alert("uploaded")</script>'
    contract, files = fixture(column=attack, unit='<svg onload="alert(1)">')
    paper = {**contract["paper"], "filename": '<img src=x onerror="alert(1)">.pdf'}
    contract = build_contract(
        **{key: contract[key] for key in ("method", "inputs", "input_units", "dataset", "target")}, paper=paper
    )
    raw = json.loads(files["result.json"])
    raw["source_binding"] = source_binding(contract)
    raw["text"] += '\n</pre><script>alert("model")</script>'
    raw["assumptions"] = ["[open](javascript:alert(1)) <iframe src=x>"]
    files = {**files, **contract["seed_files"], "result.json": json.dumps(raw)}
    bundle = build(contract, files)
    parsed = ParsedHTML(bundle["application_html"])
    assert len(parsed.ids) == len(set(parsed.ids))
    assert sum(tag == "script" for tag, _ in parsed.tags) == 1
    assert not any(tag in {"img", "iframe", "object", "embed"} for tag, _ in parsed.tags)
    assert not any(key.lower().startswith("on") for _, attrs in parsed.tags for key in attrs)
    script = "".join(parsed.script)
    assert "uploaded" not in script and "model" not in script and "innerHTML" not in script
    expected_hash = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    assert f"script-src 'sha256-{expected_hash}'" in parsed.policy
    assert "connect-src 'none'" in parsed.policy
    assert attack not in bundle["application_html"] and attack not in bundle["plot_svg"]
    assert "<script>" not in bundle["report_markdown"]
    assert "\\[open\\]\\(javascript:" in bundle["report_markdown"]
    svg = ET.fromstring(bundle["plot_svg"])
    assert all(not key.startswith("on") and key not in {"href", "src"} for node in svg.iter() for key in node.attrib)
    assert any(attack in (node.text or "") for node in svg.iter())


def test_regression_view_has_distinct_accessible_fit_residual_and_table_controls():
    contract, files = fixture("linear_regression")
    bundle = build(contract, files)
    parsed = ParsedHTML(bundle["application_html"])
    assert len(parsed.ids) == len(set(parsed.ids))
    assert {attrs["data-panel"] for _, attrs in parsed.tags if "data-panel" in attrs} == {"fit", "residual", "table"}
    assert bundle["result"]["series"] == [
        {"observation": i, "x": i, "y": 2 * i + 1, "fitted": 2 * i + 1, "residual": 0} for i in range(1, 5)
    ]
    assert bundle["result"]["axis_labels"] == {"x": "x (s)", "y": "y (m)"}


def test_display_truncation_does_not_truncate_computed_metrics():
    contract, files = fixture(rows=list(range(220)), target={"metric": "mean", "value": 109.5, "absolute_tolerance": 0})
    bundle = build(contract, files)
    assert len(bundle["result"]["series"]) == 200
    assert bundle["result"]["series_truncated"] is True
    assert bundle["result"]["metrics"]["count"] == 220
    assert bundle["result"]["metrics"]["mean"] == 109.5
    assert "first 200 complete observations" in bundle["application_html"]


@pytest.mark.parametrize(
    "problem", ["numeric", "units", "source", "duplicate_json", "extra_key", "seed", "missing_code"]
)
def test_publish_rechecks_result_and_frozen_sources_even_with_fake_passing_summary(problem):
    contract, files = fixture()
    raw = json.loads(files["result.json"])
    if problem == "numeric":
        raw["metrics"]["mean"] = 900
    elif problem == "units":
        raw["units"]["mean"] = "wrong"
    elif problem == "source":
        raw["source_binding"]["sha256"] = "0" * 64
    elif problem == "extra_key":
        raw["trusted"] = True
    elif problem == "seed":
        files["tests/test_reproduction.py"] = "# false tests\n"
    elif problem == "missing_code":
        files.pop("analysis.py")
    files["result.json"] = json.dumps(raw)
    if problem == "duplicate_json":
        files["result.json"] = files["result.json"][:-1] + ',"method":"csv_summary"}'
    with pytest.raises(ValueError):
        build(contract, files)


@pytest.mark.parametrize("path", sorted(EXPORT_PATHS) + ["medha-manifest.json", "../outside.py"])
def test_candidate_cannot_replace_trusted_renderers_or_export_metadata(path):
    contract, files = fixture()
    files[path] = "candidate replacement"
    with pytest.raises(ValueError):
        build(contract, files)


@pytest.mark.parametrize(
    "problem",
    ["unverified", "failed_check", "missing_check", "stale_workspace", "unknown_usage_key", "secret_field", "no_calls"],
)
def test_incomplete_evidence_and_unsafe_accounting_fail_closed(problem):
    contract, files = fixture()
    verification = verification_for(contract, files)
    options = {"verification": verification}
    if problem == "unverified":
        verification["status"] = "unverified"
    elif problem == "failed_check":
        verification["checks"][0]["status"] = "fail"
    elif problem == "missing_check":
        verification["checks"].pop(0)
    elif problem == "stale_workspace":
        verification["checks"][-1]["evidence"]["binding"]["output_sha256"] = "0" * 64
    elif problem == "unknown_usage_key":
        options["usage"] = {"provider_state": "private"}
    elif problem == "secret_field":
        options["model_calls"] = [
            {"profile_id": "fixture", "provider": "fixture", "model": "fixture", "api_key": "forbidden"}
        ]
    else:
        options["model_calls"] = []
    with pytest.raises(ValueError):
        build(contract, files, **options)


def test_unknown_provider_usage_remains_unknown_in_the_export():
    contract, files = fixture()
    call = {
        "profile_id": "fixture",
        "provider": "fixture",
        "model": "fixture",
        "input_tokens": None,
        "output_tokens": None,
        "estimated_cost_usd": "0",
        "reserved_tokens": 900,
        "reserved_cost_usd": "0.05",
        "outcome": "unknown",
        "accounting_quality": "conservative",
    }
    bundle = build(contract, files, model_calls=[call])
    assert bundle["manifest"]["model_calls"][0]["input_tokens"] is None
    assert "| unknown | unknown |" in bundle["report_markdown"]
    assert "reservations are not measured usage" in bundle["report_markdown"]


def artifact_for(state):
    return SimpleNamespace(
        id="studio-id", project_id="project-id", name="Reproduction analysis", content=encode_state(state)
    )


def test_imported_studio_revision_binds_tested_source_separately_from_browser_viewer():
    contract, files = fixture()
    bundle = build(contract, files)
    state = imported_state("Reproduction", "A bounded analysis", bundle["files"], bundle["studio_proof"])
    first = view(artifact_for(state))
    assert first["template"] == "agent-reproduction-v1"
    assert first["generation_method"] == "agent_reproduction"
    assert first["execution_status"] == "tests_passed"
    assert first["test_evidence"]["revision"] == 1
    assert first["test_evidence"]["source_sha256"] == first["sha256"]
    assert first["test_evidence"]["workspace_sha256"] == content_hash(files)
    assert "web/index.html" not in first["test_evidence"]["tested_files"]
    assert first["test_evidence"]["browser_interaction"] == "unverified"
    assert revision_test_evidence(state, revision_at(state)) == first["test_evidence"]
    saved = deepcopy(state)
    bundle["files"]["analysis.py"] = "changed after construction"
    bundle["studio_proof"]["verification"]["status"] = "failed"
    assert state == saved


def test_studio_edits_and_restores_cannot_inherit_imported_execution_evidence():
    contract, files = fixture()
    bundle = build(contract, files)
    state = imported_state("Reproduction", "A bounded analysis", bundle["files"], bundle["studio_proof"])
    original_files = dict(state["revisions"][0]["files"])
    state = append_revision(state, {**original_files, "analysis.py": "# edited\n"}, "Edit analysis")
    assert view(artifact_for(state))["execution_status"] == "not_run"
    assert "test_evidence" not in view(artifact_for(state))
    state = append_revision(state, original_files, "Restore first revision")
    restored = view(artifact_for(state))
    assert restored["sha256"] == state["revisions"][0]["sha256"]
    assert restored["execution_status"] == "not_run"
    assert "test_evidence" not in restored
    assert view(artifact_for(state), revision=1)["execution_status"] == "tests_passed"


@pytest.mark.parametrize("problem", ["file_hash", "workspace_hash", "failed", "review_binding"])
def test_studio_import_rejects_mismatched_proof(problem):
    contract, files = fixture()
    bundle = build(contract, files)
    proof = deepcopy(bundle["studio_proof"])
    if problem == "file_hash":
        proof["tested_files"]["analysis.py"] = "0" * 64
    elif problem == "workspace_hash":
        proof["workspace_sha256"] = "0" * 64
    elif problem == "failed":
        proof["verification"]["status"] = "failed"
    else:
        proof["verification"]["checks"][-1]["evidence"]["binding"]["output_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        imported_state("Reproduction", "A bounded analysis", bundle["files"], proof)


def test_tampered_studio_snapshot_loses_evidence_even_if_its_snapshot_hash_is_rewritten():
    contract, files = fixture()
    bundle = build(contract, files)
    state = imported_state("Reproduction", "A bounded analysis", bundle["files"], bundle["studio_proof"])
    selected = state["revisions"][0]
    selected["files"]["web/index.html"] = "an altered untested browser"
    selected["sha256"] = source_hash(selected["files"])
    assert view(artifact_for(state))["execution_status"] == "not_run"
    assert "test_evidence" not in view(artifact_for(state))


def test_studio_zip_is_deterministic_and_distinguishes_original_and_edited_evidence():
    contract, files = fixture()
    bundle = build(contract, files)
    state = imported_state("Reproduction", "A bounded analysis", bundle["files"], bundle["studio_proof"])
    original = export_zip(state, "app-id", "Reproduction", 1)
    assert original == export_zip(state, "app-id", "Reproduction", 1)
    with zipfile.ZipFile(io.BytesIO(original)) as archive:
        manifest = json.loads(archive.read("medha-manifest.json"))
        assert manifest["execution_status"] == "tests_passed"
        assert manifest["test_evidence"]["revision"] == 1
        assert "browser interactions are unverified" in manifest["validation"]
        for path, record in manifest["files"].items():
            assert record["sha256"] == hashlib.sha256(archive.read(path)).hexdigest()
        assert archive.testzip() is None
    edited = append_revision(state, {**bundle["files"], "analysis.py": "# edited"}, "Edit source")
    with zipfile.ZipFile(io.BytesIO(export_zip(edited, "app-id", "Reproduction", 2))) as archive:
        manifest = json.loads(archive.read("medha-manifest.json"))
        assert manifest["execution_status"] == "not_run"
        assert "test_evidence" not in manifest
    unchanged_template = view(artifact_for(create_state("Tracker", "Ordinary reviewed template")))
    assert unchanged_template["execution_status"] == "not_run" and "test_evidence" not in unchanged_template
