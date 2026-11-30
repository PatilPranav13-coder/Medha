"""Frozen source contracts and mocked execution of the reviewed check program.

No candidate program is executed here. Subprocess calls in the trusted fixed
test script are replaced with measurements calculated by existing reviewed code.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
from types import ModuleType, SimpleNamespace

import pytest
from sqlalchemy import func, select

from app.agent.models import AgentEvent, AgentRun
from app.agent.schemas import ApprovalRequest, RunCreate
from app.agent.service import approve_run, create_run
from app.reproduction import contracts
from app.workflows import tools as computations

from .test_agent_queue import isolated_agent_database

ANALYSIS_FIXTURE = Path(__file__).parent / "fixtures" / "reproduction_analysis.py"


def contract_arguments(method="csv_summary", csv_text=None):
    if method == "csv_summary":
        csv_text = csv_text if csv_text is not None else "group, value \na,1\nb,2\nc,3\n"
        inputs, units, metric = {"csv_text": csv_text, "column": "value"}, {"column": "m"}, "mean"
    else:
        csv_text = csv_text if csv_text is not None else "x,y\n1,3\n2,5\n3,7\n4,9\n"
        inputs = {"csv_text": csv_text, "x_column": "x", "y_column": "y"}
        units, metric = {"x_column": "s", "y_column": "m"}, "slope"
    quote = "The selected reported value is 2."
    passage = "Study results. " + quote + " Its methodology requires independent review."
    return {"method": method, "inputs": inputs, "input_units": units,
            "paper": {"document_id": "paper-source", "filename": "paper.pdf", "sha256": "1" * 64,
                      "passage_id": "paper-passage", "page": 2, "passage": passage,
                      "passage_sha256": contracts.text_hash(passage), "quote": quote},
            "dataset": {"document_id": "dataset-source", "filename": "measurements.csv", "sha256": "2" * 64,
                        "text_sha256": contracts.text_hash(csv_text)},
            "target": {"metric": metric, "value": 2, "absolute_tolerance": 0.001}}


def example_contract(method="csv_summary", csv_text=None):
    return contracts.build_contract(**contract_arguments(method, csv_text))


def result_from_config(config, csv_text):
    metrics = computations.execute(config["method"], {"csv_text": csv_text, **config["columns"]})["metrics"]
    paper = config["paper"]
    return {"schema_version": 1, "method": config["method"], "source_binding": config["source_binding"],
            "metrics": metrics, "units": config["expected_units"],
            "text": f'{paper["quote"]} [cite:{paper["passage_id"]}]',
            "citations": [{"passage_id": paper["passage_id"], "quote": paper["quote"],
                           "source_sha256": paper["sha256"], "passage_sha256": paper["passage_sha256"]}],
            "assumptions": ["Rows are independent observations under the declared units."],
            "unresolved": ["The study method has not been independently reproduced."]}


def valid_result(contract):
    return result_from_config(json.loads(contract["seed_files"]["config.json"]), contract["inputs"]["csv_text"])


@pytest.mark.parametrize("method", ["csv_summary", "linear_regression"])
def test_contract_is_stable_bound_and_keeps_uploaded_text_out_of_trusted_criteria(method):
    arguments = contract_arguments(method)
    contract = contracts.build_contract(**arguments)
    assert contract == contracts.build_contract(**copy.deepcopy(arguments))
    assert contracts.validate_contract(contract) == contract
    unsigned = {key: value for key, value in contract.items() if key != "binding_sha256"}
    assert contract["binding_sha256"] == contracts.text_hash(contracts.canonical(unsigned))
    criteria_text = contracts.canonical(contract["required_criteria"])
    assert arguments["inputs"]["csv_text"] not in criteria_text
    assert arguments["paper"]["quote"] not in criteria_text
    assert {item["verifier"] for item in contract["required_criteria"]} == {
        "reproduction_check", "numeric_check", "citation_check", "code_review_check"}
    numeric = next(item["arguments"] for item in contract["required_criteria"] if item["verifier"] == "numeric_check")
    assert set(numeric) == {"source_binding", "target"}
    assert numeric["source_binding"] == contracts.source_binding(contract)
    assert contracts.numeric_arguments(contract)["inputs"] == arguments["inputs"]
    assert len(contract["seed_files"]["tests/test_reproduction.py"].encode()) <= 8192
    assert max(map(len, contract["seed_files"].values())) <= 16384


@pytest.mark.parametrize("field", ["script", "criteria", "binding", "dataset", "quote", "extra"])
def test_tampering_cannot_be_hidden_by_recomputing_only_the_outer_hash(field):
    contract = example_contract()
    if field == "script":
        contract["seed_files"]["tests/test_reproduction.py"] = "import unittest\n"
    elif field == "criteria":
        contract["required_criteria"] = contract["required_criteria"][:1]
    elif field == "binding":
        contract["required_criteria"][0]["arguments"]["source_binding"]["sha256"] = "0" * 64
    elif field == "dataset":
        contract["inputs"]["csv_text"] = "value\n99\n"
    elif field == "quote":
        contract["paper"]["quote"] = "A fabricated quotation."
    else:
        contract["unexpected"] = "policy cannot add unknown fields"
    contract["binding_sha256"] = contracts.text_hash(contracts.canonical(
        {key: value for key, value in contract.items() if key != "binding_sha256"}))
    with pytest.raises(ValueError):
        contracts.validate_contract(contract)


@pytest.mark.parametrize("mutation", [
    lambda value: value.update(method="arbitrary_program"),
    lambda value: value["inputs"].update(column="absent"),
    lambda value: value["inputs"].update(command="python analysis.py"),
    lambda value: value["input_units"].update(column=" m "),
    lambda value: value["paper"].update(page=True),
    lambda value: value["paper"].update(sha256="bad"),
    lambda value: value["paper"].update(passage_sha256="0" * 64),
    lambda value: value["paper"].update(quote="Unstated claim"),
    lambda value: value["dataset"].update(text_sha256="0" * 64),
    lambda value: value["dataset"].update(document_id="paper-source"),
    lambda value: value["target"].update(value=float("inf")),
    lambda value: value["target"].update(value=True),
    lambda value: value["target"].update(value=10**500),
    lambda value: value["target"].update(absolute_tolerance=-1),
    lambda value: value["target"].update(metric="unsupported"),
])
def test_invalid_or_ambiguous_contract_inputs_fail_closed(mutation):
    arguments = contract_arguments()
    mutation(arguments)
    with pytest.raises(ValueError):
        contracts.build_contract(**arguments)


def test_csv_utf8_limit_is_bytes_and_original_hash_is_distinct_from_text_hash():
    original = example_contract()
    assert original["dataset"]["sha256"] != original["dataset"]["text_sha256"]
    arguments = contract_arguments(csv_text="value,notes\n1," + "界" * 3000 + "\n")
    with pytest.raises(ValueError):
        contracts.build_contract(**arguments)


@pytest.mark.parametrize("method", ["csv_summary", "linear_regression"])
def test_valid_result_and_paper_comparison_are_separate_from_numerical_validation(method):
    contract = example_contract(method)
    result = valid_result(contract)
    assert contracts.validate_result(contract, json.dumps(result)) == result
    assert contracts.compare_paper_target(contract, result)["status"] == "matched"
    arguments = contract_arguments(method)
    arguments["target"]["value"] = 50
    different = contracts.build_contract(**arguments)
    result = valid_result(different)
    comparison = contracts.compare_paper_target(different, result)
    assert comparison["status"] == "different"
    assert comparison["target"] == 50 and comparison["difference"] == 48
    assert comparison["scope"] == "numeric_agreement_only"


@pytest.mark.parametrize("mutation", [
    lambda value: value.update(schema_version=True),
    lambda value: value.update(extra="unreviewed field"),
    lambda value: value["source_binding"].update(sha256="0" * 64),
    lambda value: value["units"].update(mean="cm"),
    lambda value: value["metrics"].update(mean=float("nan")),
    lambda value: value["metrics"].update(count=True),
    lambda value: value["metrics"].pop("mean"),
    lambda value: value["citations"][0].update(source_sha256="0" * 64),
    lambda value: value["citations"][0].update(quote="Changed quote"),
    lambda value: value.update(text="No quote or marker"),
    lambda value: value.update(assumptions=[]),
    lambda value: value.update(unresolved=[" "]),
])
def test_result_schema_and_provenance_cannot_be_weakened(mutation):
    contract = example_contract()
    result = valid_result(contract)
    mutation(result)
    with pytest.raises(ValueError, match="invalid_reproduction_result"):
        contracts.validate_result(contract, result)


def test_result_rejects_duplicate_json_keys_and_oversized_text():
    contract = example_contract()
    result = json.dumps(valid_result(contract))
    with pytest.raises(ValueError):
        contracts.validate_result(contract, '{"schema_version":9,' + result[1:])
    with pytest.raises(ValueError):
        contracts.validate_result(contract, " " * 16385 + result)


def test_undefined_statistics_are_null_and_not_claimed_as_independent_numeric_passes():
    contract = example_contract(csv_text="value\n2\n")
    result = valid_result(contract)
    assert result["metrics"]["sample_standard_deviation"] is None
    assert contracts.validate_result(contract, result) == result
    checks = contracts.numeric_arguments(contract)["checks"]
    assert not any(check["metric"] == "sample_standard_deviation" for check in checks)
    result["metrics"]["sample_standard_deviation"] = 0
    with pytest.raises(ValueError):
        contracts.validate_result(contract, result)


def fixed_module(tmp_path, contract):
    for path, text in contract["seed_files"].items():
        destination = tmp_path / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(text, encoding="utf-8")
    (tmp_path / "analysis.py").write_text(ANALYSIS_FIXTURE.read_text(), encoding="utf-8")
    (tmp_path / "result.json").write_text(json.dumps(valid_result(contract)), encoding="utf-8")
    module = ModuleType("reviewed_reproduction_checks")
    module.__file__ = str(tmp_path / "tests" / "test_reproduction.py")
    # This loads only the reviewed fixed test functions. Candidate source is
    # never imported, evaluated or executed; all subprocess calls are mocked.
    exec(compile(contracts.FIXED_TEST_SCRIPT, module.__file__, "exec"), module.__dict__)
    return module


@pytest.mark.parametrize("method", ["csv_summary", "linear_regression"])
def test_fixed_checks_use_fresh_data_and_cleanup_without_host_candidate_execution(tmp_path, monkeypatch, method):
    data = " value ,unused\n1,kept\n  ,  \n2,kept\n3,kept\n" if method == "csv_summary" else " x , y \n1,3\n , \n2,5\n3,7\n"
    contract = example_contract(method, data)
    module = fixed_module(tmp_path, contract)
    measurements = []

    def fake_run(command, **options):
        assert command[1:4] == ["-I", "-S", "-B"]
        assert options["stdin"] == options["stdout"] == options["stderr"] == subprocess.DEVNULL
        assert options["timeout"] == 5 and options["check"] is False
        directory = options["cwd"]
        assert directory.parent == tmp_path
        config = json.loads((directory / "config.json").read_text())
        data = (directory / "data.csv").read_text()
        measurements.append(data)
        (directory / "result.json").write_text(json.dumps(result_from_config(config, data)))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    before = sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*"))
    case = module.ReproductionChecks()
    for name in ("test_original_dataset_and_export", "test_altered_dataset_one", "test_altered_dataset_two"):
        case.setUp()
        getattr(case, name)()
    assert len(measurements) == 3 and len(set(measurements)) == 3
    assert sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*")) == before


@pytest.mark.parametrize("method", ["csv_summary", "linear_regression"])
def test_fixed_checks_reject_hardcoded_original_metrics_on_altered_data(tmp_path, monkeypatch, method):
    contract = example_contract(method)
    module = fixed_module(tmp_path, contract)

    def fake_hardcoded(_command, **options):
        (options["cwd"] / "result.json").write_text(json.dumps(valid_result(contract)))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(module.subprocess, "run", fake_hardcoded)
    case = module.ReproductionChecks()
    case.setUp()
    with pytest.raises(AssertionError):
        case.test_altered_dataset_one()
    assert not list(tmp_path.glob("reproduction-check-*"))


def test_generic_approval_cannot_remove_mandatory_reproduction_checks(tmp_path):
    contract = example_contract()
    with isolated_agent_database(tmp_path) as factory:
        with factory() as db:
            run = create_run(db, "owner-one", RunCreate(goal="Reproduce the selected computation.",
                             acceptance_criteria=contract["required_criteria"]))
            run.flags = {**run.flags, "reproduction": contract, "tainted": True}
            run.state = "waiting_approval"
            run.pending_approval = {"kind": "plan", "approval_hash": "a" * 64,
                                    "action": {"acceptance_criteria": contract["required_criteria"]}}
            db.commit()
            run_id = run.id
        with factory() as db:
            with pytest.raises(ValueError, match="reproduction_criteria_required"):
                approve_run(db, "owner-one", run_id, ApprovalRequest(approval_hash="a" * 64,
                            acceptance_criteria=contract["required_criteria"][:1]))
        with factory() as db:
            assert db.get(AgentRun, run_id).state == "waiting_approval"
            extra = {"description": "Also retain the existing evidence check.", "verifier": "citation_check",
                     "arguments": {"target": {"source": "workspace", "path": "result.json"}, "minimum_citations": 1}}
            approved = approve_run(db, "owner-one", run_id, ApprovalRequest(approval_hash="a" * 64,
                                   acceptance_criteria=[*contract["required_criteria"], extra]))
            assert approved.state == "queued" and len(approved.acceptance_criteria) == 5


def test_generic_tool_approval_checks_mandatory_criteria_again(tmp_path):
    contract = example_contract()
    with isolated_agent_database(tmp_path) as factory:
        with factory() as db:
            run = create_run(db, "owner-one", RunCreate(goal="Reproduce the selected computation."))
            run.flags = {**run.flags, "reproduction": contract}
            run.state = "waiting_approval"
            run.pending_approval = {"kind": "tool", "approval_hash": "a" * 64, "action": {}}
            db.commit()
            with pytest.raises(ValueError, match="reproduction_criteria_required"):
                approve_run(db, "owner-one", run.id, ApprovalRequest(approval_hash="a" * 64))


def test_run_creation_can_participate_in_an_atomic_caller_transaction(tmp_path):
    with isolated_agent_database(tmp_path) as factory:
        with factory() as db:
            run = create_run(db, "owner-one", RunCreate(goal="Stage all frozen sources atomically."), commit=False)
            assert run.id and db.scalar(select(func.count()).select_from(AgentEvent)) == 1
            with factory() as observer:
                assert observer.get(AgentRun, run.id) is None
            db.rollback()
        with factory() as db:
            assert db.scalar(select(func.count()).select_from(AgentRun)) == 0
            assert db.scalar(select(func.count()).select_from(AgentEvent)) == 0
