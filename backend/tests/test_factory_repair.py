"""Automatic repairs may correct source but cannot rewrite the acceptance baseline."""
import asyncio
import json
from dataclasses import replace

import pytest

from app.factory import engine, preflight, repair, verification
from app.factory.builds import source_digest, source_zip
from app.services.model_context import PromptBudget
from .test_factory_profiles import FILES, ProtocolRunner, pins

PLAN = {"tasks": [{"id": "client", "paths": ["client.ts"]}, {"id": "api", "paths": ["server.py"]}]}


def baseline():
    return repair.guard(FILES, PLAN, {}, source_digest(source_zip(FILES)))


@pytest.mark.parametrize("mode", ["skip", "weaken", "replace", "unchanged"])
def test_repair_cannot_replace_or_remove_tests(mode, monkeypatch):
    pins(monkeypatch)
    files = dict(FILES)
    if mode != "unchanged":
        files["client.ts"] += "\n// edited"
    if mode == "skip":
        del files["tests/test_app.py"]
    if mode == "weaken":
        files["tests/client.test.mjs"] = "test('pass', () => {})"
    if mode == "replace":
        files["tests/__init__.py"] = "def load_tests(*args): return []"
    policy = baseline()
    runner = ProtocolRunner()
    result = asyncio.run(verification.verify({"platforms": ["web"], "files": files, "repair_guard": policy}, runner=runner))
    assert not runner.calls and not result["passed"] and result["checks"][0]["error"]["category"] == "regression"
    assert all("filename" not in build for build in result["builds"])
    again = repair.guard(files, PLAN, {"repair_guard": policy}, result["source_sha256"])
    assert again["tests_sha256"] == policy["tests_sha256"]


def test_repair_assignment_boundaries():
    with pytest.raises(ValueError):
        repair.validate_replan(PLAN, baseline())
    revised = {**PLAN, "repair_tasks": ["api"]}
    repair.validate_replan(revised, baseline())
    revised["tasks"] = [{"id": "api", "paths": ["client.ts", "server.py"]}]
    with pytest.raises(ValueError):
        repair.validate_replan(revised, baseline())


def test_untrusted_diagnostics_only_convey_known_paths_and_bounded_line_numbers():
    trace = 'File "/workspace/server.py", line 3\nFile "/workspace/other.py", line 1\nsqlite3.OperationalError: private'
    error = repair.test_failure(trace, FILES, "python")
    result = {"checks": [{"error": error, "status": "failed"}]}
    repair.diagnose(result, PLAN)
    assert error["category"] == "database" and error["owners"] == ["api"]
    assert "private" not in json.dumps(error) and "other.py" not in json.dumps(error)
    assert not repair.excerpts({"client.ts": "private"}, [error])
    excerpt, = repair.excerpts({"server.py": "line1\nline2\n" + "a" * 900}, [error])
    assert len(excerpt["source"]) == 800
    assert repair.test_failure("File /workspace/client.js:22:4", {"client.js": ""}, "node")["category"] == "ui"


def test_native_health_requires_both_tokenizer_and_gateway_capacity(monkeypatch):
    def unavailable():
        raise ValueError("private location")
    monkeypatch.setattr(preflight.native_model, "verify_native", unavailable)
    failure = preflight.measure()
    assert failure["reason"] == "checkpoint_or_runtime_unavailable" and "private" not in str(failure)
    monkeypatch.setattr(preflight.native_model, "verify_native", lambda: {"parameters": 42, "checkpoint_sha256": "a" * 64})
    for size, ready in ((128, False), (256, False), (16384, True)):
        monkeypatch.setattr(preflight.native_model, "native_prompt_budget", lambda: PromptBudget(size, 64))
        result = preflight.measure()
        assert result["ready"] == ready and result["inference_executed"] is False


def test_repair_limit_zero_stops_automatic_replan(monkeypatch, signed_in):
    from app.db import SessionLocal
    from app.factory.models import FactoryRun
    from .test_factory_scheduler import planner, specialist

    monkeypatch.setattr(engine, "settings", replace(engine.settings, factory_repair_limit=0))
    project = signed_in.post("/api/projects", json={"name": "Budget"}).json()["id"]
    owner = signed_in.get("/api/auth/me").json()["id"]

    async def failed(_):
        return {"passed": False, "checks": [{"status": "failed"}], "builds": []}

    def step():
        return asyncio.run(engine.run_once(SessionLocal, planner, specialist, failed))

    with SessionLocal() as db:
        ident = engine.create_run(db, project, owner, "Build a test service", ["web"], 3, 2000).id
    assert step()
    with SessionLocal() as db:
        engine.control(db, db.get(FactoryRun, ident), "approve")
    for _ in range(8):
        if not step():
            break
    with SessionLocal() as db:
        run = db.get(FactoryRun, ident)
        assert run.status == "blocked" and run.repair_rounds == 0 and run.revision == 1


def test_browser_fixture_cannot_be_redirected_to_a_candidate_or_external_url():
    from scripts.factory_browser import ROUTES, reviewed_files
    with pytest.raises(ValueError, match="Unreviewed"):
        reviewed_files(b"changed application")
    for path in ("/", "/tasks/1", "/projects", "/projects/42", "/client.js"):
        assert ROUTES.fullmatch(path)
    for path in ("/../", "//example.invalid", "/tasks/2?cmd=test", "/projects/1?x", "/projects/../", "/projects/1/tasks",
                 "https://example.invalid", "/unknown"):
        assert not ROUTES.fullmatch(path)
