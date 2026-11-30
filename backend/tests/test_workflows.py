"""Acceptance checks for approved, reproducible computational research."""
from __future__ import annotations

import json
import math

import pytest

from app.db import SessionLocal
from app.workflows import tools
from app.workflows.models import ResearchRun


def project(client, name="Numerical research"):
    response = client.post("/api/projects", json={"name": name})
    assert response.status_code == 201
    return response.json()["id"]


def create(client, project_id, tool="brayton_sweep", inputs=None, **extra):
    response = client.post(f"/api/projects/{project_id}/runs", json={
        "objective": "Compare the candidate models with a reproducible calculation.",
        "hypothesis": "Increasing pressure ratio increases ideal efficiency under the stated assumptions.",
        "protocol": "Review the inputs, calculate the sweep, inspect reference checks.",
        "variables": {"independent": "pressure ratio", "dependent": "ideal thermal efficiency"},
        "assumptions": ["Ideal gas; constant gamma; no losses."],
        "tool_id": tool, "inputs": inputs or {}, **extra,
    })
    assert response.status_code == 201, response.text
    return response.json()


def approved_run(client, project_id, run):
    prefix = f"/api/projects/{project_id}/runs/{run['id']}"
    approved = client.post(f"{prefix}/approve", json={"input_hash": run["input_hash"]})
    assert approved.status_code == 200
    response = client.post(f"{prefix}/execute")
    assert response.status_code == 200, response.text
    return response.json()


def test_review_execute_idempotency_and_repeatability(signed_in):
    pid = project(signed_in)
    run = create(signed_in, pid, inputs={"pressure_ratio_min": 4, "pressure_ratio_max": 9, "gamma": 2, "points": 2})
    path = f"/api/projects/{pid}/runs/{run['id']}"
    assert run["status"] == "pending_review" and run["evidence_level"] == "proposed"
    assert run["result"] is None
    assert signed_in.post(f"{path}/execute").status_code == 409
    assert signed_in.post(f"{path}/approve", json={"input_hash": "0" * 64}).status_code == 409
    completed = approved_run(signed_in, pid, run)
    assert completed["status"] == "completed" and completed["evidence_level"] == "simulated"
    assert completed["result"]["series"][0]["efficiency"] == pytest.approx(0.5)
    assert completed["result"]["series"][1]["efficiency"] == pytest.approx(2 / 3)
    assert all(step["status"] == "completed" for step in completed["steps"])
    assert [event["action"] for event in completed["events"]] == ["created", "approved", "started", "completed"]
    assert signed_in.post(f"{path}/execute").json()["events"] == completed["events"]
    replay = signed_in.post(f"{path}/replay")
    assert replay.status_code == 201 and replay.json()["status"] == "pending_review"
    assert replay.json()["parent_run_id"] == run["id"]
    second = approved_run(signed_in, pid, replay.json())
    compared = signed_in.get(f"/api/projects/{pid}/runs/compare", params={"left": run["id"], "right": second["id"]})
    assert compared.status_code == 200
    assert compared.json()["same_inputs"] and compared.json()["identical_results"]
    report = signed_in.get(f"{path}/report")
    assert report.status_code == 200
    assert completed["result_hash"] in report.text and run["input_hash"] in report.text
    assert report.headers["cache-control"] == "no-store"
    assert signed_in.get(f"{path}/report?format=json").json()["result"] == completed["result"]


def test_csv_reference_statistics_and_interval():
    small = tools.execute("csv_summary", {"column": "value", "csv_text": "value,group\n1,a\n2,a\n3,a\n4,a\n,b\n"})
    assert small["metrics"]["mean"] == 2.5
    assert small["metrics"]["sample_standard_deviation"] == pytest.approx(math.sqrt(5 / 3))
    assert small["metrics"]["missing_rows"] == 1
    assert small["mean_interval_95"] is None
    large = tools.execute("csv_summary", {"column": "value", "csv_text": "value\n" + "\n".join(str(x) for x in range(1, 31))})
    assert large["metrics"]["mean"] == 15.5
    assert large["metrics"]["sample_standard_deviation"] == pytest.approx(math.sqrt(77.5))
    radius = 1.959963984540054 * math.sqrt(77.5 / 30)
    assert large["mean_interval_95"] == pytest.approx([15.5 - radius, 15.5 + radius])


def test_regression_and_ode_independent_references():
    regression = tools.execute("linear_regression", {"csv_text": "x,y\n1,3\n2,5\n3,7\n4,9", "x_column": "x", "y_column": "y"})
    assert regression["metrics"]["slope"] == 2
    assert regression["metrics"]["intercept"] == 1
    assert regression["metrics"]["r_squared"] == 1
    decay = tools.execute("decay_ode", {"initial_value": 1, "decay_rate": 1, "duration": 1, "steps": 100})
    assert decay["metrics"]["final_value"] == pytest.approx(1 / math.e, abs=1e-9)
    assert decay["verification"]["passed"]


def test_project_and_run_isolation_and_authenticated_reports(signed_in):
    first = project(signed_in)
    run = create(signed_in, first)
    second = project(signed_in, "Another project")
    fake = f"/api/projects/{second}/runs/{run['id']}"
    assert signed_in.get(fake).status_code == 404
    path = f"/api/projects/{first}/runs/{run['id']}"
    signed_in.post("/api/auth/logout")
    assert signed_in.get(path).status_code == 401
    assert signed_in.get(f"{path}/report").status_code == 401
    assert signed_in.post("/api/auth/register", json={"email": "other@example.com", "password": "unrelated-user-password"}).status_code == 201
    for endpoint in (path, f"{path}/report", f"/api/projects/{first}/runs"):
        assert signed_in.get(endpoint).status_code == 404
    assert signed_in.post(f"{path}/approve", json={"input_hash": run["input_hash"]}).status_code == 404
    assert signed_in.post(f"{path}/execute").status_code == 404
    assert signed_in.post(f"{path}/replay").status_code == 404


def test_csv_snapshot_survives_document_deletion(signed_in):
    pid = project(signed_in)
    document = signed_in.post(f"/api/projects/{pid}/documents", files={"file": ("measurements.csv", b"value\n2\n4\n6", "text/csv")})
    assert document.status_code == 201, document.text
    doc_id = document.json()["id"]
    run = create(signed_in, pid, tool="csv_summary", inputs={"column": "value"}, document_id=doc_id)
    assert run["source"]["document_id"] == doc_id
    assert len(run["source"]["text_sha256"]) == 64
    assert signed_in.delete(f"/api/projects/{pid}/documents/{doc_id}").status_code == 204
    done = approved_run(signed_in, pid, run)
    assert done["result"]["metrics"]["mean"] == 4
    assert done["inputs"]["csv_text"] == "value\n2\n4\n6"


@pytest.mark.parametrize("tool, inputs", [
    ("shell", {"command": "whoami"}),
    ("formula_sweep", {"spec_json": '{"parameters":{},"formulas":{"x":"read(1)"},"checks":[]}'}),
    ("formula_sweep", {"spec_json": "x" * 16385}),
    ("formula_sweep", {"spec_json": '{"parameters":{},"parameters":{}}'}),
    ("brayton_sweep", {"gamma": "Infinity"}),
    ("brayton_sweep", {"points": 201}),
    ("brayton_sweep", {"pressure_ratio_min": 10, "pressure_ratio_max": 2}),
    ("brayton_sweep", {"expression": "__import__('os')"}),
    ("brayton_sweep", {"points": True}),
    ("decay_ode", {"decay_rate": 100, "duration": 100, "steps": 4}),
    ("csv_summary", {"column": "v", "csv_text": "v\nNaN"}),
    ("csv_summary", {"column": "v", "csv_text": "v,v\n1,2"}),
    ("csv_summary", {"column": "v", "csv_text": "v\n1,2"}),
    ("csv_summary", {"column": "v", "csv_text": "v\n=1+2"}),
    ("csv_summary", {"column": "missing", "csv_text": "v\n1"}),
    ("csv_summary", {"column": "v", "csv_text": "v\n" + "1\n" * 10001}),
    ("linear_regression", {"x_column": "x", "y_column": "y", "csv_text": "x,y\n1,2\n1,3\n1,4"}),
])
def test_tool_limits_and_allowlist(signed_in, tool, inputs):
    pid = project(signed_in)
    response = signed_in.post(f"/api/projects/{pid}/runs", json={"objective": "Check the input constraints", "tool_id": tool, "inputs": inputs})
    assert response.status_code == 422, response.text
    assert signed_in.get(f"/api/projects/{pid}/runs").json() == []


def test_tool_change_requires_review_and_failed_runs_have_new_attempts(signed_in, monkeypatch):
    pid = project(signed_in)
    run = create(signed_in, pid)
    path = f"/api/projects/{pid}/runs/{run['id']}"
    signed_in.post(f"{path}/approve", json={"input_hash": run["input_hash"]})
    original_hash = tools.source_hash
    monkeypatch.setattr(tools, "source_hash", lambda: "f" * 64)
    assert signed_in.post(f"{path}/execute").status_code == 409
    monkeypatch.setattr(tools, "source_hash", original_hash)

    def broken(*_args):
        raise RuntimeError("private data must not appear in event logs")

    monkeypatch.setattr(tools, "execute", broken)
    failed = signed_in.post(f"{path}/execute").json()
    assert failed["status"] == "failed" and failed["error_code"] == "tool_failed"
    assert failed["result"] is None
    assert "private data" not in str(failed["events"])
    assert signed_in.post(f"{path}/execute").status_code == 409
    assert signed_in.post(f"{path}/replay").json()["status"] == "pending_review"


def test_snapshot_tampering_fails_closed(signed_in):
    pid = project(signed_in)
    run = create(signed_in, pid)
    with SessionLocal() as db:
        stored = db.get(ResearchRun, run["id"])
        stored.inputs = {**stored.inputs, "gamma": 1.7}
        db.commit()
    response = signed_in.post(f"/api/projects/{pid}/runs/{run['id']}/approve", json={"input_hash": run["input_hash"]})
    assert response.status_code == 409


def test_catalog_describes_execution_without_claiming_sandbox(signed_in):
    result = signed_in.get("/api/tools")
    assert result.status_code == 200
    assert {tool["id"] for tool in result.json()["tools"]} == {
        "formula_sweep", "csv_summary", "linear_regression", "brayton_sweep", "decay_ode"}
    assert result.json()["arbitrary_code_execution"] is False


def test_formula_sweep_requires_review_and_preserves_failures_in_report(signed_in, monkeypatch):
    pid = project(signed_in)
    spec = {"parameters": {"p": [2, 3]}, "formulas": {"power": "p**2"},
            "checks": [{"name": "limit", "op": "le", "left": "power", "right": "5"}]}
    # Preview validates the grammar and budget; computing the cases needs approval.
    with monkeypatch.context() as ctx:
        ctx.setattr(tools.lab, "_calculate", lambda *_: pytest.fail("evaluation before approval"))
        run = create(signed_in, pid, tool="formula_sweep", inputs={"spec_json": json.dumps(spec)})
        path = f"/api/projects/{pid}/runs/{run['id']}"
        assert run["status"] == "pending_review" and run["result"] is None
        assert signed_in.post(f"{path}/execute").status_code == 409
    done = approved_run(signed_in, pid, run)
    assert done["status"] == "failed" and done["error_code"] == "verification_failed"
    assert done["evidence_level"] == "computed"
    assert done["result"]["metrics"] == {"case_count": 2, "check_count": 2, "failure_count": 1}
    assert done["result"]["cases"][1]["outputs"] == {"power": 9}
    assert signed_in.get(f"{path}/report?format=json").json()["result"] == done["result"]
