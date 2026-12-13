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
    assert set(registry.REGISTRY) == {"node_web@1", "node_server@1", "python_app@1", "python_pdf@1"}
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
            return SandboxResult(0, checks={"tests": counts, "lint": {"status": "pass"}}, **options)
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
