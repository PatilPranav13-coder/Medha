import asyncio
import copy
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.factory import builds, graph, model_io, planning, specialists
from app.gateway import profiles, service
from app.gateway.adapters import ProviderAdapter
from app.gateway.models import ModelProfile
from app.gateway.service import Gateway
from app.gateway.types import GatewayEvent, GatewayRequest, ProviderProfile
from app.db import SessionLocal


def task(key, role, paths, dependencies=()):
    return {"id": key, "role": role, "description": "Implement the specified objective.",
            "dependencies": list(dependencies), "paths": paths, "priority": 5, "acceptance": ["Verify the user journey."]}


def webplan():
    return {"prd": "Create an accessible site.", "features": ["Accessible navigation"], "stack": ["Python"],
            "architecture": "HTTP server and HTML frontend, verified by HTTP tests.", "tasks": [
                task("server", "backend", ["server.py"]), task("page", "frontend", ["index.html"]),
                task("tests", "qa", ["tests/__init__.py", "tests/test_http.py"], ["server", "page"]),
                task("review", "security", [], ["server", "page"])]}


def payload():
    return {"run_id": str(uuid4()), "user_id": "owner", "project_id": "project", "description": "Build a site",
            "platforms": ["web"], "plan": webplan(), "token_budget": 80_000}


def test_registry_and_project_specific_dag():
    validated = planning.validate_plan(webplan(), ["web"])
    assert len(specialists.registry()) == 17
    assert not {t["role"] for t in validated["tasks"]} & {"ios", "macos", "android", "windows"}
    assert sum(not t["dependencies"] for t in validated["tasks"]) == 2
    additional = task("contrast", "custom-color", [], ["page"])
    value = webplan()
    value["tasks"].append(additional)
    value["specialists"] = [{"id": "custom-color", "specialization": "Assess colour contrast."}]
    assert planning.validate_plan(value, ["web"])["tasks"][-1]["role"] == "custom-color"
    assert "public_reference" not in specialists._tools("custom-color")


def test_plan_and_source_export_share_the_same_file_limit():
    value = webplan()
    for index in range(builds.MAX_SOURCE_FILES - 4):
        value["tasks"][index % 2]["paths"].append(f"src/file{index}.txt")
    accepted = planning.validate_plan(value, ["web"])
    graph.validate_plan(accepted)
    files = {path: "small" for task_spec in accepted["tasks"] for path in task_spec["paths"]}
    assert len(files) == builds.MAX_SOURCE_FILES and builds.source_zip(files)
    value["tasks"][0]["paths"].append("src/extra.txt")
    with pytest.raises(ValueError, match="source export limit"):
        planning.validate_plan(value, ["web"])
    with pytest.raises(ValueError, match="workspace_quota"):
        graph.validate_plan(value)


def test_integration_enforces_aggregate_export_size():
    tasks = []
    for index in range(7):
        files = {f"src/{index}/{name}.txt": "x" * 200_000 for name in range(3)}
        tasks.append(SimpleNamespace(key=str(index), spec={"paths": list(files)},
                                     result={"files": files, "summary": "Fixture"}))
    with pytest.raises(ValueError, match="workspace_quota"):
        graph.integrate(tasks)


@pytest.mark.parametrize("change", ["cycle", "unknown_dep", "overlap", "reserved", "nested", "platform", "review",
                                    "missing_server", "undefined", "bad_repair", "parent", "device"])
def test_cto_refuses_invalid_deliverables(change):
    value = webplan()
    a, b, qa, review = value["tasks"]
    if change == "cycle":
        a["dependencies"] = ["review"]
    elif change == "unknown_dep":
        a["dependencies"] = ["unknown"]
    elif change == "overlap":
        b["paths"] = ["Server.py"]
    elif change == "reserved":
        b["paths"] = [".GitHub/workflows/release.yml"]
    elif change == "nested":
        b["paths"] = ["server.py/child"]
    elif change == "device":
        b["paths"] = ["CON.txt"]
    elif change == "platform":
        b["role"] = "android"
    elif change == "undefined":
        b["role"] = "custom-agent"
    elif change == "review":
        review["dependencies"] = ["page"]
    elif change == "missing_server":
        a["paths"] = ["main.py"]
    elif change == "bad_repair":
        value["repair_tasks"] = ["missing-task"]
    else:
        b["paths"] = ["../other/file"]
    with pytest.raises(ValueError):
        planning.validate_plan(value, ["web"])


def test_replan_receives_previous_state_and_returns_measured_usage(monkeypatch):
    seen = []

    async def complete(_payload, messages, routing):
        assert routing == "planning"
        seen.extend(messages)
        return dict(webplan(), repair_tasks=["page"]), {"tokens": 700}

    monkeypatch.setattr(model_io, "complete_json", complete)
    result = asyncio.run(planning.plan({**payload(), "previous_plan": webplan(), "previous_tasks": [
        {"status": "completed", "id": "page"}], "previous_verification": {"passed": False, "checks": [
            {"name": "startup", "status": "failed", "detail": "Missing document title."}],
            "builds": [{"artifact_b64": "binary-value-never-prompted"}]}}))
    assert result["repair_tasks"] == ["page"] and result["usage"]["tokens"] == 700
    assert "Missing document title" in seen[1]["content"] and "binary-value-never-prompted" not in str(seen)


def test_scoped_file_read_and_model_steps(monkeypatch):
    base = payload()
    spec = base["plan"]["tasks"][0]
    spec["dependencies"] = ["contract"]
    archive = {"contract": {"files": {"api.txt": "Dependency contract revision 10"}, "summary": "API spec"}}
    requests = [{"tool": "read_dependency", "task_id": "contract", "path": "api.txt"},
                {"files": {"server.py": "print('test')"}, "summary": "Implemented the server.", "issues": []}]
    history = []

    async def complete(p, messages, routing):
        assert routing == "code" and p["task"]["role"] == "backend"
        history.append(copy.deepcopy(messages))
        return requests.pop(0), {"tokens": 23, "profile_id": "local"}

    monkeypatch.setattr(model_io, "complete_json", complete)
    result = asyncio.run(specialists.execute({**base, "task": spec, "dependencies": archive}))
    assert result["usage"]["tokens"] == 46
    assert result["tool_calls"][0]["tool"] == "read_dependency"
    assert "Dependency contract revision 10" in history[1][-1]["content"]
    assert "<UNTRUSTED_TOOL_RESULT>" in history[1][-1]["content"]


@pytest.mark.parametrize("response", [
    {"tool": "read_dependency", "task_id": "other", "path": "secret.py"},
    {"tool": "read_workspace", "path": "../other.py"},
    {"tool": "public_reference", "topic": "storage"},
    {"tool": "shell", "command": "example"},
    {"tool": "read_workspace", "path": "secrets.txt"},
    {"files": {"other.py": "not granted"}, "summary": "Oops", "issues": []},
    {"files": {}, "summary": "No files", "issues": []},
    {"files": {}, "summary": "Issue", "issues": ["Owner authorization missing"]},
])
def test_agent_rejects_ungranted_tools_and_files(monkeypatch, response):
    async def complete(*args):
        return response, {"tokens": 13}
    monkeypatch.setattr(model_io, "complete_json", complete)
    data = payload()
    with pytest.raises(model_io.ModelFailure) as err:
        asyncio.run(specialists.execute({**data, "task": data["plan"]["tasks"][0], "dependencies": {}}))
    assert err.value.usage["tokens"] == 13


def test_research_only_sends_curated_subject_and_records_sources(monkeypatch):
    requests = [{"tool": "public_reference", "topic": "forms"},
                {"summary": "MDN documents form validation.", "issues": [], "files": {}}]
    queries = []

    async def lookup(query):
        queries.append(query)
        return [{"url": "https://developer.mozilla.org/docs/Web", "snippet": "HTML forms"}]

    async def complete(*args):
        return requests.pop(0), {"tokens": 20}
    monkeypatch.setattr(model_io, "complete_json", complete)
    monkeypatch.setattr(specialists, "search_public_docs", lookup)
    data = payload()
    data["description"] = "Private experiment"
    result = asyncio.run(specialists.execute({**data, "task": task("research", "research", []), "dependencies": {}}))
    assert queries == [specialists.PUBLIC_TOPICS["forms"]] and "Private" not in queries[0]
    assert result["tool_calls"][0]["sources"] == ["https://developer.mozilla.org/docs/Web"]
    with pytest.raises(ValueError):
        asyncio.run(specialists._tool(data, {"tool": "public_reference", "topic": "https://untrusted.invalid"}, "research"))


def test_private_evidence_scope(signed_in):
    owner = signed_in.get("/api/auth/me").json()["id"]
    project = signed_in.post("/api/projects", json={"name": "Private research"}).json()["id"]
    signed_in.post(f"/api/projects/{project}/documents", files={"file": ("notes.txt", b"Ceramic expansion at 346 K.")})
    data = {"project_id": project, "user_id": owner}
    name, passages = asyncio.run(specialists._tool(data, {"tool": "project_search", "query": "ceramic"}, "research"))
    assert name == "project_search" and passages[0]["filename"] == "notes.txt"
    with pytest.raises(ValueError):
        asyncio.run(specialists._tool({**data, "user_id": "other-owner"}, {"tool": "project_search", "query": "ceramic"}, "research"))


def test_native_profile_requires_local_text_and_honours_call_ceiling(monkeypatch):
    from app.services import native_model
    data = {"id": "test-native", "model": "test-revision", "provider": "medha_native", "base_url": "",
            "context_window": 8192, "max_output_tokens": 1024, "supports_tools": False, "supports_streaming": False,
            "tier": "cheap", "enabled": True}
    assert profiles.validate_profile(data)["base_url"] == ""
    for extra in ({"api_key_env": "CREDENTIAL"}, {"base_url": "https://example.invalid"}, {"supports_tools": True}):
        with pytest.raises(ValueError):
            profiles.validate_profile({**data, **extra})
    recorded = []

    def native(messages, *, max_new_tokens, cancelled):
        assert not cancelled()
        recorded.append((messages, max_new_tokens))
        return "{}", 12, 2, "test-checkpoint"

    monkeypatch.setattr(native_model, "native_status", lambda: {"configured": True})
    monkeypatch.setattr(native_model, "generate_native", native)
    profile = ProviderProfile("id", "medha_native", "", "revision", supports_tools=False, supports_streaming=False)
    request = GatewayRequest([{"role": "user", "content": "Generate JSON"}], max_output_tokens=7)

    async def events():
        return [e async for e in ProviderAdapter().stream(profile, request)]
    result = asyncio.run(events())
    assert recorded[0][1] == 7 and result[-1].type == "stop"
    assert result[-2].data == {"input_tokens": 12, "output_tokens": 2}


def test_profile_pinning_and_accounting(signed_in, monkeypatch):
    for module in (service, profiles, model_io):
        monkeypatch.setattr(module, "settings", replace(module.settings, agent_enabled=True, agent_daily_tokens=20000,
            agent_global_daily_tokens=20000, agent_daily_cost_usd="0", agent_global_daily_cost_usd="0"))
    monkeypatch.delenv("MEDHA_FACTORY_AUTO_PROFILES", raising=False)
    owner = signed_in.get("/api/auth/me").json()["id"]
    data = {**payload(), "user_id": owner}
    messages = [{"role": "user", "content": "Return JSON"}]
    for name, host in (("local", "http://ollama:11434"), ("other", "https://other.invalid")):
        with SessionLocal() as db:
            db.add(ModelProfile(id=name, model=name, base_url=host, provider="openai_compat", enabled=True,
                                context_window=8192, max_output_tokens=512, tier="cheap"))
            db.commit()
    calls = []

    class Adapter:
        async def stream(self, profile, request):
            calls.append(profile.id)
            yield GatewayEvent("text_delta", {"text": '{"ok":true}'})
            yield GatewayEvent("usage", {"input_tokens": 7, "output_tokens": 4})
            yield GatewayEvent("stop", {"reason": "stop"})

    monkeypatch.setattr(model_io, "Gateway", lambda db: Gateway(db, adapter=Adapter()))
    obj, usage = asyncio.run(model_io.complete_json(data, messages, "code"))
    assert obj == {"ok": True} and usage["tokens"] == 11 and usage["profile_id"] == "local"
    assert len(usage["calls"]) == 1 and usage["calls"][0]["quality"] == "reported"

    class Failed:
        async def stream(self, profile, request):
            calls.append(profile.id)
            yield GatewayEvent("error", {"code": "provider_unavailable", "retryable": True})
    monkeypatch.setattr(model_io, "Gateway", lambda db: Gateway(db, adapter=Failed()))
    with pytest.raises(model_io.ModelFailure) as err:
        asyncio.run(model_io.complete_json(data, messages, "code"))
    assert err.value.usage["tokens"] > 0
    assert calls == ["local", "local"]


def test_extra_dependency_never_enters_the_prompt(monkeypatch):
    async def unexpected(*args):
        pytest.fail("Other workspaces must be rejected before model invocation.")
    monkeypatch.setattr(model_io, "complete_json", unexpected)
    base = payload()
    with pytest.raises(model_io.ModelFailure, match="assigned scope"):
        asyncio.run(specialists.execute({**base, "task": base["plan"]["tasks"][0],
                                         "dependencies": {"outside": {"files": {"hidden.py": "private"}}}}))


def test_plan_schema_reaches_only_opted_in_profiles_and_counts_toward_budget(signed_in, monkeypatch):
    from app.gateway.adapters import _request

    for module in (service, profiles, model_io):
        monkeypatch.setattr(module, "settings", replace(module.settings, agent_enabled=True, agent_daily_tokens=100_000,
            agent_global_daily_tokens=100_000, agent_daily_cost_usd="0", agent_global_daily_cost_usd="0"))
    owner = signed_in.get("/api/auth/me").json()["id"]
    with SessionLocal() as db:
        db.add(ModelProfile(id="local-schema", model="local", base_url="http://ollama:11434", provider="openai_compat",
                            enabled=True, context_window=16000, max_output_tokens=1200, tier="cheap"))
        db.commit()
    calls = []
    class Adapter:
        async def stream(self, profile, request):
            assert request.max_output_tokens > 0
            calls.append((_request(profile, request)[1], service.estimate_input_tokens(request), request.timeout_seconds))
            yield GatewayEvent("text_delta", {"text": '{"ok":true}'})
            yield GatewayEvent("usage", {"input_tokens": 10, "output_tokens": 4})
            yield GatewayEvent("stop", {"reason": "stop"})

    monkeypatch.setattr(model_io, "Gateway", lambda db: Gateway(db, adapter=Adapter()))
    messages = [{"role": "user", "content": "Create a plan."}]
    data = {**payload(), "user_id": owner, "model": "local-schema", "response_schema": planning.response_schema()}
    monkeypatch.setenv("MEDHA_FACTORY_SCHEMA_PROFILES", "different-profile")
    asyncio.run(model_io.complete_json(data, messages, "planning"))
    monkeypatch.setattr(model_io, "settings", replace(model_io.settings, factory_model_timeout_seconds=600))
    monkeypatch.setenv("MEDHA_FACTORY_SCHEMA_PROFILES", "local-schema")
    asyncio.run(model_io.complete_json(data, messages, "planning"))
    assert "response_format" not in calls[0][0]
    assert calls[1][0]["response_format"]["json_schema"]["schema"]["properties"]["tasks"]["type"] == "array"
    assert calls[1][1] > calls[0][1]
    assert calls[0][2] is None and calls[1][2] == 600
    with pytest.raises(model_io.ModelFailure) as err:
        asyncio.run(model_io.complete_json({**data, "remaining_tokens": calls[1][1]}, messages, "planning"))
    assert err.value.code == "factory_model_budget" and len(calls) == 2
