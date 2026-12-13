"""Offline policy and protocol checks. No image builds, network or candidate execution."""
import asyncio
import base64
from copy import deepcopy
from dataclasses import FrozenInstanceError
import hashlib
import io
import json
from pathlib import Path

import pytest

from app.factory import builds, verification
from app.factory.profiles import acquire, registry
from app.sandbox.checks import COUNT_FIELDS
from app.sandbox.runner import SandboxResult
from .test_sandbox_runner import FakeDocker

PIN = "sha256:" + "a" * 64
FILES = registry.prepare({"server.py": "# server", "tests/__init__.py": "", "tests/test_app.py": "# tests",
                          "client.ts": "export const x = 1;", "tests/client.test.mjs": "// suite"}, "typescript")


def pins(monkeypatch):
    for profile in registry.REGISTRY.values():
        monkeypatch.setenv(f"MEDHA_FACTORY_{profile.name.upper()}_SHA256", PIN)


def test_immutable_policy_and_toolchain_match_the_existing_lock():
    lock = json.loads((Path(__file__).parents[2] / "frontend/package-lock.json").read_text())
    pinned = lock["packages"]["node_modules/typescript"]
    assert {k: pinned[k] for k in registry.APPROVED["typescript"]} == registry.APPROVED["typescript"]
    assert set(registry.REGISTRY) == {"node_web@1", "python_app@1", "python_pdf@1"}
    with pytest.raises(TypeError):
        registry.REGISTRY["bad"] = registry.NODE
    with pytest.raises(FrozenInstanceError):
        registry.NODE.network = "host"
    for name in (*registry.MANIFESTS, "client.js"):
        with pytest.raises(builds.BuildError):
            registry.prepare({name: "override"}, "typescript")


def test_health_and_launch_require_the_exact_operator_image_and_limits(monkeypatch):
    runner = FakeDocker()
    pins(monkeypatch)
    assert asyncio.run(registry.health(runner))["ready"]
    for pin in ("latest", "", "sha256:" + "b" * 64):
        monkeypatch.setenv("MEDHA_FACTORY_NODE_WEB_SHA256", pin)
        assert not asyncio.run(registry.health(runner))["ready"]
        result = asyncio.run(runner.run("node", {"x.js": ""}, ["node", "x.js"], registry.NODE.limits, image_id=pin))
        assert result.error_code == "sandbox_unavailable"
    assert not any(args[0] == "run" for args, _, _ in runner.calls)
    pins(monkeypatch)
    runner.facts["CpuCfsQuota"] = False
    assert not asyncio.run(registry.health(runner))["ready"]


class RegistryFixture:
    calls = 0

    def open(self, url, timeout):
        assert url == registry.APPROVED["typescript"]["resolved"] and timeout == 30
        self.calls += 1
        response = io.BytesIO(b"verified-package")
        response.geturl = lambda: url
        response.status = 200
        return response


def test_registry_gate_verifies_origin_cache_size_and_integrity(tmp_path, monkeypatch):
    fixture = RegistryFixture()
    release = deepcopy(acquire.APPROVED["typescript"])
    release["integrity"] = "sha512-" + base64.b64encode(hashlib.sha512(b"verified-package").digest()).decode()
    monkeypatch.setattr(acquire, "APPROVED", {"typescript": release})
    path = acquire.acquire(tmp_path, opener=fixture)
    assert acquire.acquire(tmp_path, opener=fixture) == path and fixture.calls == 1
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        acquire.acquire(tmp_path, opener=fixture)
    path.unlink()
    monkeypatch.setattr(acquire, "LIMIT", 5)
    with pytest.raises(ValueError):
        acquire.acquire(tmp_path, opener=fixture)
    assert not path.exists()
    release["resolved"] = "https://example.invalid/alternate"
    with pytest.raises(ValueError):
        acquire.acquire(tmp_path, opener=fixture)
    with pytest.raises(ValueError):
        acquire.NoRedirect().redirect_request()
    assert fixture.calls == 2


@pytest.mark.parametrize("path,replacement", [
    ("package.json", '{"scripts":{"preinstall":"bad"}}'),
    ("package.json", FILES["package.json"].replace("5.9.3", "^5.9.3")),
    ("package.json", '{"private":false,' + FILES["package.json"][1:]),
    ("package-lock.json", FILES["package-lock.json"].replace("sha512-", "sha256-")),
    ("package-lock.json", FILES["package-lock.json"].replace("registry.npmjs.org", "example.invalid")),
    ("medha.build.json", '{"network":"host","image":"custom"}'),
    ("medha.build.json", FILES["medha.build.json"].replace("node_web@1", "node_web@2")),
    ("medha.build.json", None), ("client.ts", None), ("tests/client.test.mjs", None),
    ("requirements.txt", "unapproved==1"), ("pyproject.toml", "[build-system]\nrequires=['x']"),
    ("pyproject.toml", "[project.optional-dependencies]\nfoo=['x']"),
    ("foo/package.json", "{}"), ("node_modules/x/config.json", "{}"), ("client.js", "override"),
    ("tsconfig.json", "{}"), ("yarn.lock", "data"), ("setup.py", "pass"),
])
def test_deny_unreviewed_inputs_before_any_container(path, replacement, monkeypatch):
    pins(monkeypatch)
    files = dict(FILES)
    if replacement is None:
        del files[path]
    else:
        files[path] = replacement
    runner = FakeDocker()
    monkeypatch.setenv("MEDHA_FACTORY_WEB_BUILD_URL", "https://example.invalid")
    result = asyncio.run(verification.verify({"platforms": ["web"], "files": files}, runner=runner))
    assert not result["passed"] and not runner.calls
    assert result["checks"][-1]["error"]["category"] == "dependency"


class ProtocolRunner:
    def __init__(self, mode="pass"):
        self.mode = mode
        self.calls = []

    async def run(self, language, files, command, limits, *, image_id, check_mode, discard_changes):
        assert image_id == PIN and limits.max_output_bytes == 65536
        self.calls.append(command)
        options = {"resource_use": {"image_id": PIN}, "stderr": "never expose diagnostics from user code"}
        if self.mode == "timeout":
            return SandboxResult(124, error_code="timeout", **options)
        if command[1] == "medha_factory_compile.cjs":
            assert set(files) == {"client.ts", command[1]} and not discard_changes
            broken = "broken" in files["client.ts"]
            diagnostics = [{"code": 2322, "line": 99, "column": 14, "message": "private"}] if broken else []
            outputs = {"client.js": "compiled"}
            if self.mode == "extra":
                outputs["server.py"] = "override"
            return SandboxResult(int(broken), json.dumps({"version": registry.TS, "diagnostics": diagnostics}),
                                 changed_files=outputs, **options)
        assert discard_changes
        if command[1] == "medha_factory_compile.py":
            return SandboxResult(0, '{"version":"3.11.18","diagnostics":[]}', **options)
        assert files["client.js"] == "compiled"
        if check_mode:
            count = 2 if language == "node" else 4
            counts = dict.fromkeys(COUNT_FIELDS, 0)
            counts.update(total=count, passed=count, status="pass")
            if self.mode == "skips" and language == "node":
                counts["skipped"] = 1
            return SandboxResult(0, checks={"tests": counts, "lint": {"status": "pass", "checked_files": 3}}, **options)
        record = {"observed_http": 200, "startup_ms": 34, "api_status": 200,
                  "asset_sha256": builds.source_digest(b"compiled"), "untrusted": "private"}
        if self.mode in record:
            del record[self.mode]
        return SandboxResult(0, json.dumps(record), **options)


@pytest.mark.parametrize("mode", ["pass", "timeout", "extra", "skips", "api_status", "asset_sha256"])
def test_output_contract_and_receipt_redaction(monkeypatch, mode):
    pins(monkeypatch)
    runner = ProtocolRunner(mode)
    result = asyncio.run(verification.verify({"platforms": ["web"], "files": FILES}, runner=runner))
    assert result["passed"] == (mode == "pass")
    assert "private" not in json.dumps(result) and "never expose" not in json.dumps(result)
    build, = result["builds"]
    if mode == "pass":
        assert len(runner.calls) == 5
        for key in ("sha256", "source_sha256", "size_bytes", "asset_sha256", "outputs"):
            with pytest.raises(builds.BuildError):
                asyncio.run(builds.artifact_bytes({**build, key: None}, FILES, "p", "u"))
    else:
        assert "filename" not in build and "outputs" not in build


def test_archive_rejects_unbound_proofs_and_source_substitution(monkeypatch):
    from types import SimpleNamespace
    from app.factory.engine import _archive_web
    pins(monkeypatch)
    run = SimpleNamespace(files=FILES, revision=1, archive_bytes=0, prior_verification={})
    proof = asyncio.run(verification.verify({"platforms": ["web"], "files": FILES}, runner=ProtocolRunner()))
    for mode in ("hash", "missing", "old", "image"):
        rejected = deepcopy(proof)
        if mode == "hash":
            rejected["source_sha256"] = "0" * 64
        if mode == "missing":
            rejected["checks"].pop()
        if mode == "old":
            rejected["builds"][0]["revision"] = 2
        if mode == "image":
            rejected["checks"][-1]["resources"]["image_id"] = "sha256:" + "e" * 64
        with pytest.raises(ValueError):
            _archive_web(run, SimpleNamespace(id="v"), rejected)
    assert run.archive_bytes == 0


@pytest.mark.parametrize("defect", [
    "missing_counts", "empty_suite", "boolean_count", "skipped", "failed", "missing_api", "startup_status",
    "bad_latency", "wrong_command", "compiler", "compiler_diagnostics", "oom", "duplicate_check",
    "duplicate_build", "empty_lint", "false_exit", "stale_repair",
])
def test_reject_inconsistent_web_measurements_before_archiving(monkeypatch, defect):
    from types import SimpleNamespace
    from app.factory import engine, repair

    pins(monkeypatch)
    run = SimpleNamespace(files=FILES, revision=1, archive_bytes=0, prior_verification={})
    if defect == "stale_repair":
        run.prior_verification["repair_guard"] = {"tests_sha256": repair.test_fingerprint(FILES),
                                                  "failed_sha256": "0" * 64}
    proof = asyncio.run(verification.verify({"platforms": ["web"], "files": FILES, **run.prior_verification},
                                            runner=ProtocolRunner()))
    assert proof["passed"]
    checks = {c["name"]: c for c in proof["checks"]}
    counts = checks["Client tests"]["counts"]
    if defect == "missing_counts":
        del checks["Unit and integration tests"]["counts"]
    elif defect == "empty_suite":
        counts.update(total=0, passed=0)
    elif defect == "boolean_count":
        counts.update(total=True, passed=True)
    elif defect in ("skipped", "failed"):
        counts[defect] = 1
    elif defect == "missing_api":
        del checks["HTTP startup"]["api_status"]
    elif defect == "startup_status":
        checks["HTTP startup"]["observed_http"] = 503
    elif defect == "bad_latency":
        checks["HTTP startup"]["startup_ms"] = -1
    elif defect == "wrong_command":
        checks["Client tests"]["command"] = ["node", "--version"]
    elif defect == "compiler":
        checks["Python compilation"]["compiler"] = "other"
    elif defect == "compiler_diagnostics":
        checks["TypeScript compilation"]["diagnostics"] = [{"code": 2322}]
    elif defect == "oom":
        checks["Client tests"]["resources"]["oom_killed"] = True
    elif defect == "duplicate_check":
        proof["checks"].append(dict(checks["Client tests"]))
    elif defect == "duplicate_build":
        proof["builds"].append(dict(proof["builds"][0]))
    elif defect == "empty_lint":
        checks["Static analysis"]["files"] = 0
    elif defect == "false_exit":
        checks["Client tests"]["exit_code"] = False
    elif defect == "stale_repair":
        checks["Regression protection"]["failed_sha256"] = "1" * 64
    attempt = SimpleNamespace(id="test", result={})
    with pytest.raises(ValueError, match="invalid_verification_result"):
        engine._archive_web(run, attempt, proof)
    assert not attempt.result and not run.archive_bytes


def test_complete_plan_requires_exactly_one_receipt_per_target():
    from app.factory.graph import verification_passed
    web = {"platform": "web", "status": "passed"}
    ios = {"platform": "ios", "status": "passed"}
    success = {"passed": True, "checks": [{"status": "passed"}]}
    assert verification_passed({**success, "builds": [ios, web]}, ["web", "ios"])
    for invalid in ([web, web], [web], [ios, web, {**web, "status": "failed"}], [web, ios, ios]):
        assert not verification_passed({**success, "builds": invalid}, ["web", "ios"])


@pytest.mark.parametrize("damage", ["http", "missing_checks", "malformed_checks", "malformed_receipt", "missing_outputs_legacy"])
def test_download_rechecks_archived_evidence_without_builder_environment(signed_in, monkeypatch, damage):
    from app.db import SessionLocal
    from app.factory import engine, graph
    from app.factory.models import FactoryAttempt

    pins(monkeypatch)
    project = signed_in.post("/api/projects", json={"name": "Build receipts"}).json()["id"]
    owner = signed_in.get("/api/auth/me").json()["id"]
    with SessionLocal() as db:
        run = engine.create_run(db, project, owner, "Create a sample web application", ["web"], 1, 5000)
        run.files = FILES
        proof = asyncio.run(verification.verify({"platforms": ["web"], "files": FILES}, runner=ProtocolRunner()))
        attempt = FactoryAttempt(run_id=run.id, task_key="__verify", role="verification", revision=1,
                                 status="completed", reserved=0, digest=graph.digest(FILES))
        db.add(attempt)
        db.flush()
        engine._archive_web(run, attempt, proof)
        run.verification = proof
        run.status = "completed"
        db.commit()
        path = f"/api/projects/{project}/factory/{run.id}"
        attempt_id = attempt.id
    for profile in registry.REGISTRY.values():
        monkeypatch.delenv(f"MEDHA_FACTORY_{profile.name.upper()}_SHA256")
    url = path + "/builds/web"
    assert signed_in.get(url).status_code == 200
    with SessionLocal() as db:
        attempt = db.get(FactoryAttempt, attempt_id)
        saved = deepcopy(attempt.result)
        if damage == "http":
            next(c for c in saved["receipt"]["checks"] if c["name"] == "HTTP startup")["api_status"] = 503
        elif damage == "missing_checks":
            del saved["receipt"]["checks"]
        elif damage == "malformed_checks":
            saved["receipt"]["checks"] = ["bad stage"]
        elif damage == "malformed_receipt":
            saved["receipt"] = ["invalid"]
        else:
            from app.factory.profiles.evidence import saved_web
            del saved["receipt_sha256"]
            attempt.result = deepcopy(saved)
            assert saved_web(attempt)
            del saved["receipt"]["builds"][0]["outputs"]
        attempt.result = saved
        db.commit()
    assert signed_in.get(url).status_code == 404
    assert signed_in.get(url, params={"attempt_id": attempt_id}).status_code == 404
    state = signed_in.get(path).json()
    assert state["status"] == "blocked" and not state["verification"]["passed"]
    assert not state["build_history"][0]["downloadable"]
    if damage in {"missing_checks", "malformed_checks", "malformed_receipt"}:
        assert state["build_history"][0]["checks"] == []
    assert not state["verification"]["builds"][0]["downloadable"]
    # Source remains available for debugging independently of the compiled package.
    source_status = 404 if damage == "malformed_receipt" else 200
    assert signed_in.get(f"{path}/attempts/{attempt_id}/source").status_code == source_status
