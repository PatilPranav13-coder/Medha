"""Builtin handlers are exercised through real schemas and grants with local fakes."""
from __future__ import annotations

import asyncio
import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from threading import Barrier
from uuid import UUID, uuid4

import httpx
import jsonschema
import pytest
from app.agent.context_store import store_content
from app.agent.models import AgentRun, AgentStep
from app.agent.queue import claim_next
from app.agent.runtime import ToolError
from app.agent.schemas import RunCreate
from app.agent.service import create_run
from app.agent.tools import builtins
from app.agent.tools import registry as registry_module
from app.agent.tools.builtins import BoundedPaperClient, make_builtin_registry
from app.agent.tools.policy import action_binding, configure_allowance
from app.agent.tools.registry import RegistryRuntime
from app.models import Memory, Project, new_id
from app.sandbox.runner import SandboxResult
from app.services import retrieval
from sqlalchemy import func, select

from .test_agent_context_retrieval import add_document, add_memory
from .test_agent_queue import expire_claim, isolated_agent_database


class FakeSandboxClient:
    def __init__(self, result=None):
        self.calls = []
        self.result = result

    async def execute(self, run, action_id, operation, specification):
        self.calls.append((run.id, run.user_id, run.lease_token, action_id, operation, specification))
        if self.result is not None:
            return self.result
        revision = hashlib.sha256(b"fixture workspace").hexdigest()
        content_hash = hashlib.sha256(b"fixture").hexdigest()
        if operation == "workspace_list":
            return {"files": [], "workspace_revision": revision}
        if operation == "workspace_read":
            return {"path": specification["path"], "content": "fixture", "offset": 0,
                    "next_offset": 7, "total_characters": 7, "truncated": False,
                    "sha256": content_hash, "workspace_revision": revision}
        if operation == "workspace_write":
            data = specification["content"].encode()
            return {"path": specification["path"], "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                    "workspace_revision": revision}
        return {**asdict(SandboxResult(exit_code=0, stdout="fixture")), "changed_files": [],
                "workspace_revision": revision}


@pytest.fixture
def database(tmp_path, monkeypatch):
    monkeypatch.setattr(registry_module, "settings", replace(registry_module.settings, agent_enabled=True))
    monkeypatch.setattr(builtins, "settings", replace(builtins.settings, sandbox_enabled=True, openalex_enabled=False))
    monkeypatch.delenv("MEDHA_OPENALEX_API_KEY", raising=False)
    monkeypatch.delenv("MEDHA_SEMANTIC_SCHOLAR_API_KEY", raising=False)

    async def no_embedding_transfer(_texts):
        raise AssertionError("Builtin evidence search must stay local.")

    monkeypatch.setattr(retrieval, "embed_texts", no_embedding_transfer)
    with isolated_agent_database(tmp_path) as factory:
        specs = list(make_builtin_registry(factory, sandbox_client=FakeSandboxClient()))
        with factory() as db:
            db.add_all([
                Project(id="owned-project", user_id="owner-one", name="Owned", instructions="Owner settings."),
                Project(id="other-project", user_id="owner-one", name="Separate"),
                Project(id="foreign-project", user_id="owner-two", name="Foreign"),
            ])
            db.flush()
            for owner in ("owner-one", "owner-two"):
                configure_allowance(
                    db, owner, [spec.name for spec in specs], sorted({spec.permission for spec in specs}),
                )
            db.commit()
        yield factory


def context(factory, names, *, project_id="owned-project", user_id="owner-one", sandbox=None, paper_factory=None):
    registry = make_builtin_registry(factory, sandbox_client=sandbox or FakeSandboxClient(),
                                     paper_client_factory=paper_factory)
    runtime = RegistryRuntime(registry, factory)
    with factory() as db:
        run_id = create_run(db, user_id, RunCreate(goal="Exercise bounded builtin tools.", project_id=project_id,
                                                 tool_allowlist=names, preapproved_tools=names)).id
    claim = claim_next(factory)
    assert claim.run_id == run_id
    with factory() as db:
        run = db.get(AgentRun, run_id)
        db.expunge(run)
    return runtime, run


def action(factory, runtime, run, name, arguments):
    prepared = runtime.prepare(run, {"name": name, "arguments": arguments})
    with factory() as db:
        current = db.get(AgentRun, run.id)
        step_id = new_id()
        db.add(AgentStep(id=step_id, run_id=run.id, sequence=current.next_sequence,
                         type="tool_call", data={"execution_started": True, "action": action_binding(prepared)}))
        current.next_sequence += 1
        current.checkpoint = {**current.checkpoint, "active_step_id": step_id}
        db.commit()
    return prepared, step_id


def invoke(factory, runtime, run, name, arguments):
    prepared, step_id = action(factory, runtime, run, name, arguments)
    return asyncio.run(runtime.execute(run, prepared, step_id))


def test_catalog_contains_reviewed_tools_and_substantive_result_schemas(database):
    registry = make_builtin_registry(database)
    assert {spec.name for spec in registry} == {
        "project_search", "evidence_search", "paper_search", "memory_read", "memory_write", "context_fetch",
        "csv_summary", "linear_regression", "brayton_sweep", "decay_ode", "workspace_read", "workspace_write",
        "workspace_list", "run_python", "run_node", "run_tests",
    }
    for spec in registry:
        jsonschema.Draft202012Validator.check_schema(spec.arguments_schema)
        jsonschema.Draft202012Validator.check_schema(spec.result_schema)
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.Draft202012Validator(spec.result_schema).validate({"unexpected": True})
    assert registry.get("evidence_search").risk == "read"
    assert registry.get("paper_search").risk == "network"
    assert registry.get("memory_write").risk == "write"


def test_project_search_returns_only_owned_run_project_metadata(database):
    owned = add_document(database)
    add_document(database, project_id="other-project")
    add_document(database, project_id="foreign-project", user_id="owner-two")
    runtime, run = context(database, ["project_search"])
    result = invoke(database, runtime, run, "project_search", {"query": "MEASUREMENT"})
    assert [item["document_id"] for item in result["documents"]] == [owned]
    assert result["documents"][0]["chunk_count"] == 1
    assert "extracted_text" not in result["documents"][0]
    assert result["project_id"] == "owned-project"


@pytest.mark.parametrize("query", ["%", "_", "' OR 1=1 --"])
def test_project_search_treats_sql_wildcards_and_injection_as_literal_data(database, query):
    add_document(database)
    runtime, run = context(database, ["project_search"])
    assert invoke(database, runtime, run, "project_search", {"query": query})["documents"] == []


def test_evidence_tool_preserves_ids_and_quotes_without_implicit_semantic_calls(database, monkeypatch):
    monkeypatch.setattr(retrieval, "settings", replace(retrieval.settings, embedding_model="fixture-embedding"))
    document = add_document(database, embedding=[1.0, 0.0])
    runtime, run = context(database, ["evidence_search"])
    result = invoke(database, runtime, run, "evidence_search", {"query": "impedance"})
    assert result["method"] == "local_bm25"
    assert result["semantic_passages"] == 1
    assert result["embedding_model"] is None
    assert result["passages"][0]["document_id"] == document
    assert result["passages"][0]["passage"] == "The impedance was 47 ohms."
    assert str(UUID(result["passages"][0]["passage_id"])) == result["passages"][0]["passage_id"]
    with pytest.raises(ToolError, match="invalid_arguments"):
        runtime.prepare(run, {"name": "evidence_search", "arguments": {"query": "impedance", "use_semantic": True}})


def test_memory_read_is_owner_project_and_global_scoped(database):
    global_id = add_memory(database, "Global preference.")
    project_id = add_memory(database, "Measured impedance.", project_id="owned-project")
    add_memory(database, "Another project impedance.", project_id="other-project")
    add_memory(database, "Other owner impedance.", user_id="owner-two", project_id="foreign-project")
    runtime, run = context(database, ["memory_read"])
    result = invoke(database, runtime, run, "memory_read", {"query": "impedance"})
    assert {item["id"] for item in result["memories"]} == {global_id, project_id}
    general_runtime, general = context(database, ["memory_read"], project_id=None)
    general_result = invoke(database, general_runtime, general, "memory_read", {})
    assert [item["id"] for item in general_result["memories"]] == [global_id]


def test_local_handler_rechecks_owner_and_active_lease_before_reading(database):
    runtime, run = context(database, ["project_search"])
    prepared, step_id = action(database, runtime, run, "project_search", {})
    with database() as db:
        current = db.get(AgentRun, run.id)
        current.user_id = "owner-two"
        db.commit()
    with pytest.raises(ToolError, match="permission_denied"):
        asyncio.run(runtime.registry.get("project_search").handler(run, prepared.arguments, step_id))


def test_memory_write_commits_one_create_and_receipt_then_retries_without_recreating_deleted_content(database):
    runtime, run = context(database, ["memory_write"])
    arguments = {"label": "Measurement", "content": "The impedance was measured."}
    prepared, step_id = action(database, runtime, run, "memory_write", arguments)
    first = asyncio.run(runtime.execute(run, prepared, step_id))
    second = asyncio.run(runtime.execute(run, prepared, step_id))
    assert first == second
    assert str(UUID(first["memory"]["id"])) == first["memory"]["id"]
    with database() as db:
        assert db.scalar(select(func.count()).select_from(Memory)) == 1
        memory = db.get(Memory, first["memory"]["id"])
        assert memory.user_id == run.user_id and memory.project_id == run.project_id
        assert db.get(AgentStep, step_id).data[builtins.MEMORY_RECEIPT]["result"] == first
        assert db.get(Project, run.project_id).instructions == "Owner settings."
        db.delete(memory)
        db.commit()
    # A new runtime represents restart after the write committed but before the
    # worker recorded completion. The owner's subsequent deletion must stand.
    restarted = RegistryRuntime(make_builtin_registry(database), database)
    assert asyncio.run(restarted.execute(run, prepared, step_id)) == first
    with database() as db:
        assert db.scalar(select(func.count()).select_from(Memory)) == 0


def test_memory_retry_rejects_changed_content_instead_of_mutating_the_existing_memory(database):
    runtime, run = context(database, ["memory_write"])
    prepared, step_id = action(database, runtime, run, "memory_write", {"label": "One", "content": "Original."})
    original = asyncio.run(runtime.execute(run, prepared, step_id))
    with pytest.raises(ToolError, match="invalid_arguments"):
        asyncio.run(runtime.registry.get("memory_write").handler(run, {"label": "One", "content": "Changed."}, step_id))
    with database() as db:
        assert db.get(Memory, original["memory"]["id"]).content == "Original."


def test_memory_write_rechecks_lease_after_registry_authorization(database):
    runtime, run = context(database, ["memory_write"])
    prepared, step_id = action(database, runtime, run, "memory_write", {"label": "One", "content": "Original."})
    class ClaimLike:
        run_id = run.id
    expire_claim(database, ClaimLike())
    replacement = claim_next(database)
    assert replacement.token != run.lease_token
    with pytest.raises(ToolError, match="permission_denied"):
        asyncio.run(runtime.registry.get("memory_write").handler(run, prepared.arguments, step_id))
    with database() as db:
        assert db.scalar(select(func.count()).select_from(Memory)) == 0


def test_memory_quota_is_atomic_across_concurrent_runs(database, monkeypatch):
    monkeypatch.setattr(builtins, "MAX_OWNER_MEMORIES", 1)
    contexts = [context(database, ["memory_write"]) for _ in range(4)]
    prepared = [(runtime, run, *action(database, runtime, run, "memory_write",
                {"label": "Bounded memory", "content": "Concurrent fixture."})) for runtime, run in contexts]
    barrier = Barrier(len(prepared))

    def write(item):
        runtime, run, proposal, step_id = item
        barrier.wait(timeout=10)
        try:
            return asyncio.run(runtime.execute(run, proposal, step_id))
        except ToolError as error:
            return error.code

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(write, prepared))
    assert sum(isinstance(item, dict) for item in outcomes) == 1
    assert outcomes.count("tool_unavailable") == 3
    with database() as db:
        assert db.scalar(select(func.count()).select_from(Memory)) == 1


def test_memory_write_rejects_known_credential_content_before_creating_rows(database, monkeypatch):
    marker = "ephemeral-credential-" + uuid4().hex
    monkeypatch.setenv("MEDHA_AI_API_KEY", marker)
    runtime, run = context(database, ["memory_write"])
    with pytest.raises(ToolError, match="invalid_arguments"):
        runtime.prepare(run, {"name": "memory_write", "arguments": {"label": "Credentials", "content": marker}})
    with database() as db:
        assert db.scalar(select(func.count()).select_from(Memory)) == 0


@pytest.mark.parametrize("name,arguments,metric,value", [
    ("csv_summary", {"csv_text": "x\n1\n2\n3\n", "column": "x"}, "mean", 2),
    ("linear_regression", {"csv_text": "x,y\n1,3\n2,5\n3,7\n", "x_column": "x", "y_column": "y"}, "slope", 2),
    ("brayton_sweep", {"pressure_ratio_min": 1.0, "pressure_ratio_max": 2.0}, "minimum_efficiency", 0),
    ("decay_ode", {}, "analytic_final_value", 0.006737946999085467),
])
def test_registered_computations_reuse_deterministic_results_and_provenance(database, name, arguments, metric, value):
    runtime, run = context(database, [name])
    result = invoke(database, runtime, run, name, arguments)
    assert result["metrics"][metric] == pytest.approx(value)
    assert result["tool_id"] == name and result["tool_version"] == "1.0.0"
    assert len(result["tool_source_sha256"]) == 64
    assert result["verification"]["passed"] is True
    assert result["warnings"] and result["method"]


@pytest.mark.parametrize("name,arguments", [
    ("csv_summary", {"csv_text": "x\n__import__('os').system('ignored')\n", "column": "x"}),
    ("linear_regression", {"csv_text": "x,y\n1,3\n1,5\n1,7\n", "x_column": "x", "y_column": "y"}),
    ("brayton_sweep", {"pressure_ratio_min": 20.0, "pressure_ratio_max": 2.0}),
    ("decay_ode", {"decay_rate": 100.0, "duration": 10000.0, "steps": 4}),
])
def test_computational_input_injection_and_invalid_numerics_fail_before_execution(database, name, arguments):
    runtime, run = context(database, [name])
    with pytest.raises(ToolError, match="invalid_arguments"):
        runtime.prepare(run, {"name": name, "arguments": arguments})


@pytest.mark.parametrize("name,arguments,operation", [
    ("workspace_list", {}, "workspace_list"),
    ("workspace_read", {"path": "NOTES.md"}, "workspace_read"),
    ("workspace_write", {"path": "report.txt", "content": "fixture"}, "workspace_write"),
    ("run_python", {"command": ["python", "main.py"], "files": {"main.py": "print(1)"}}, "execute"),
    ("run_node", {"command": ["node", "main.js"], "files": {"main.js": "console.log(1)"}}, "execute"),
    ("run_tests", {"language": "python", "command": ["python", "-m", "unittest", "discover"]}, "execute"),
])
def test_sandbox_tools_delegate_owner_run_and_stable_identity_to_the_queue(database, name, arguments, operation):
    client = FakeSandboxClient()
    runtime, run = context(database, [name], sandbox=client)
    prepared, step_id = action(database, runtime, run, name, arguments)
    result = asyncio.run(runtime.execute(run, prepared, step_id))
    assert result["workspace_revision"]
    assert client.calls[0][:5] == (run.id, run.user_id, run.lease_token, step_id, operation)


@pytest.mark.parametrize("name,arguments", [
    ("workspace_read", {"path": "../outside"}),
    ("workspace_write", {"path": "/absolute", "content": "no"}),
    ("run_python", {"command": ["python", "-c", "print(1)"]}),
    ("run_node", {"command": ["node", "--test", "../outside.js"]}),
    ("run_tests", {"language": "python", "command": ["python", "main.py"]}),
    ("run_python", {"command": ["python", "main.py"], "files": {"../outside": "no"}}),
    ("run_python", {"command": ["python", "main.py"], "limits": {"network": True}}),
])
def test_sandbox_path_argument_and_limit_injection_never_enters_the_queue(database, name, arguments):
    client = FakeSandboxClient()
    runtime, run = context(database, [name], sandbox=client)
    with pytest.raises(ToolError, match="invalid_arguments"):
        runtime.prepare(run, {"name": name, "arguments": arguments})
    assert client.calls == []


def test_sandbox_flag_hides_and_disables_execution_without_a_host_fallback(database, monkeypatch):
    client = FakeSandboxClient()
    runtime, run = context(database, ["run_python"], sandbox=client)
    monkeypatch.setattr(builtins, "settings", replace(builtins.settings, sandbox_enabled=False))
    assert runtime.definitions(run) == []
    with pytest.raises(ToolError, match="tool_unavailable"):
        runtime.prepare(run, {"name": "run_python", "arguments": {"command": ["python", "main.py"]}})
    assert client.calls == []


def test_malformed_sandbox_result_cannot_be_presented_as_success(database):
    runtime, run = context(database, ["run_python"], sandbox=FakeSandboxClient({"exit_code": 0}))
    with pytest.raises(ToolError, match="invalid_result"):
        invoke(database, runtime, run, "run_python", {"command": ["python", "main.py"]})


def test_context_fetch_is_bounded_and_cannot_fetch_another_runs_content(database):
    runtime, run = context(database, ["context_fetch"])
    _, other = context(database, ["context_fetch"], user_id="owner-two", project_id="foreign-project")
    with database() as db:
        own_hash = store_content(db, run.user_id, run.id, "owned context", tainted=True)
        other_hash = store_content(db, other.user_id, other.id, "different private context", tainted=True)
        db.commit()
    result = invoke(database, runtime, run, "context_fetch", {"sha256": own_hash, "offset": 0, "length": 5})
    assert result["text"] == "owned" and result["truncated"] is True and result["tainted"] is True
    with pytest.raises(ToolError, match="invalid_arguments"):
        invoke(database, runtime, run, "context_fetch", {"sha256": other_hash})


def paper_runtime(factory, response):
    requests, configurations = [], []

    def transport(request):
        requests.append(request)
        return response(request) if callable(response) else response

    def client_factory(**kwargs):
        configurations.append(kwargs)
        return httpx.AsyncClient(transport=httpx.MockTransport(transport), **kwargs)

    runtime, run = context(factory, ["paper_search"], paper_factory=client_factory)
    return runtime, run, requests, configurations


def test_paper_search_uses_fixed_https_endpoints_no_proxy_redirects_and_metadata_only(database):
    payload = {"message": {"items": [{"DOI": "10.1234/FIXTURE", "title": ["Fixture study"]}]}}
    runtime, run, requests, configurations = paper_runtime(database, lambda _request: httpx.Response(200, json=payload))
    result = invoke(database, runtime, run, "paper_search", {"query": "fixture science", "limit": 3})
    assert len(requests) == 1
    assert str(requests[0].url).startswith("https://api.crossref.org/works?")
    assert requests[0].url.params["query.bibliographic"] == "fixture science"
    assert requests[0].headers["Accept-Encoding"] == "identity"
    assert configurations[0]["trust_env"] is False and configurations[0]["follow_redirects"] is False
    assert result["content_level"] == "metadata_only"
    assert result["papers"][0]["doi"] == "10.1234/fixture"
    assert result["providers"]["crossref"] == "ok"


def test_paper_redirect_is_not_followed_or_reported_as_success(database):
    runtime, run, requests, _ = paper_runtime(database, lambda _request: httpx.Response(
        302, headers={"Location": "http://127.0.0.1/private"}))
    result = invoke(database, runtime, run, "paper_search", {"query": "fixture"})
    assert len(requests) == 1
    assert result["providers"]["crossref"] == "unavailable" and result["papers"] == []


class StreamingBody(httpx.AsyncByteStream):
    def __init__(self, count):
        self.count = count
        self.yielded = 0
        self.closed = False

    async def __aiter__(self):
        for _ in range(self.count):
            self.yielded += 1
            yield b"x" * 8192

    async def aclose(self):
        self.closed = True


@pytest.mark.parametrize("headers,expected_chunks", [
    ({"Content-Length": str(builtins.MAX_PAPER_RESPONSE_BYTES + 1)}, 0),
    ({"Content-Encoding": "gzip"}, 0),
    ({}, 129),
])
def test_paper_response_limits_reject_oversize_and_compression_before_unbounded_reads(
    database, headers, expected_chunks,
):
    stream = StreamingBody(500)
    runtime, run, requests, _ = paper_runtime(
        database, lambda _request: httpx.Response(200, headers=headers, stream=stream),
    )
    result = invoke(database, runtime, run, "paper_search", {"query": "fixture"})
    assert result["papers"] == [] and result["providers"]["crossref"] == "unavailable"
    assert stream.yielded == expected_chunks
    assert stream.closed
    assert len(requests) == 1


def test_paper_tool_cannot_accept_an_arbitrary_destination_url(database):
    runtime, run, requests, configurations = paper_runtime(database, lambda _request: httpx.Response(200, json={}))
    with pytest.raises(ToolError, match="invalid_arguments"):
        runtime.prepare(run, {"name": "paper_search", "arguments": {"query": "fixture", "url": "https://evil.invalid"}})
    assert requests == configurations == []

    async def direct_guard():
        transport = httpx.MockTransport(lambda _request: pytest.fail("No request allowed"))
        async with httpx.AsyncClient(transport=transport) as client:
            with pytest.raises(ValueError, match="paper_endpoint_forbidden"):
                await BoundedPaperClient(client).get("https://api.crossref.org/works/../redirect")

    asyncio.run(direct_guard())
