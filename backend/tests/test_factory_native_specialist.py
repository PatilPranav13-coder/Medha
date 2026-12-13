"""Replay captured native specialist responses through the production build worker."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path

import pytest

from app.factory import builds, node_contract, repair, specialists, verification
from app.factory.model_io import decode_object
from app.factory.profiles import registry
from app.sandbox.runner import DockerRunner

from .test_factory_builds import WEB
from .test_factory_node import APP

RECORD = Path(__file__).resolve().parents[2] / "evals/capability/coding_specialist_cpu.json"
# The CPU report predates the separate Node server profile. Preserve its sample
# keys and explicitly select the server runtime for the TypeScript module.
TARGETS = {
    "python_app": ("validation.py", "auto", "server.py"),
    "node_web": ("validation.ts", registry.SERVER.name, "server.ts"),
}


def candidate(runtime: str) -> dict[str, str]:
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    sample = record["samples"][runtime]
    assert record["production_promotion_eligible"] is False
    assert sample["status"] == "pass"
    assert hashlib.sha256(sample["output"].encode()).hexdigest() == sample["output_sha256"]
    path, web_runtime, _ = TARGETS[runtime]
    # The model supplies the module only. Preserve the normal specialist
    # contract and ownership checks before the worker sees a single byte.
    result = specialists._submission(decode_object(sample["output"]), {"paths": [path]})
    if web_runtime == "auto":
        files = {**WEB, **result["files"]}
        files["tests/test_validation.py"] = """import unittest
from validation import accepts


class IntegerValidationTest(unittest.TestCase):
    def test_boundary_and_interior(self):
        accepted = set(range(11))
        for number in range(-2, 13):
            self.assertIs(accepts(number), number in accepted)
"""
    else:
        files = {key: value for key, value in APP.items() if key not in node_contract.MANAGED}
        files.update(result["files"])
        files["tests/validation.test.ts"] = """import test from "node:test";
import assert from "node:assert/strict";
import { accepts } from "../validation";
test("boundary and interior", () => {
  const accepted = new Set(Array.from({length:11}, (_, index) => index));
  for (let value = -2; value <= 12; value++) {
    assert.equal(accepts(value), accepted.has(value));
  }
});
"""
    return registry.prepare(files, web_runtime)


@pytest.mark.parametrize("runtime", TARGETS)
def test_native_submission_preserves_file_scope_and_build_contract(runtime: str) -> None:
    files = candidate(runtime)
    path, web_runtime, entrypoint = TARGETS[runtime]
    assert {path, entrypoint} <= files.keys()
    digest = builds.source_digest(builds.source_zip(files))
    if web_runtime == registry.SERVER.name:
        manifest = node_contract.build_manifest(files, digest)
        assert manifest["runtime"] == web_runtime
        assert manifest["entrypoint"] == entrypoint
    else:
        assert not registry.uses_client(files)
    with pytest.raises(ValueError, match="outside its assigned files"):
        specialists._submission({"files": {path: files[path]}, "issues": [], "summary": "Repair."},
                                {"paths": [entrypoint]})


@pytest.mark.parametrize("runtime", TARGETS)
@pytest.mark.skipif(os.getenv("MEDHA_REQUIRE_AGENT_DOCKER_TESTS") != "1", reason="Requires isolated build workers")
def test_captured_native_repair_with_application_regression_suite(runtime: str, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("URL", "TOKEN"):
        monkeypatch.delenv(f"MEDHA_FACTORY_WEB_BUILD_{key}", raising=False)
    runner = DockerRunner(docker_host=verification.settings.sandbox_docker_host)
    files = candidate(runtime)
    path, web_runtime, _ = TARGETS[runtime]
    payload = {"web_runtime": web_runtime, "platforms": ["web"], "project_id": "specialist", "user_id": "test-owner"}
    # Reintroduce the original boundary bug without altering the tests. This
    # must fail before accepting a successful build with the model's repair.
    broken = {**files, path: files[path].replace(">= 0", "> 0")}
    assert broken != files
    failure = asyncio.run(verification.verify({**payload, "files": broken}, runner=runner))
    assert not failure["passed"]
    assert any((item.get("counts") or {}).get("failed") == 1 for item in failure["checks"]), failure["checks"]
    plan = {"tasks": [{"id": "validator", "paths": [path]}]}
    guard = repair.guard(broken, plan, {}, failure["source_sha256"])
    result = asyncio.run(verification.verify({**payload, "files": files, "repair_guard": guard}, runner=runner))
    assert result["passed"], result["checks"]
    assert result["source_sha256"] != failure["source_sha256"]
    assert any(check.get("counts", {}).get("passed", 0) >= 2 for check in result["checks"])
    if web_runtime == registry.SERVER.name:
        node_contract.verify_receipt(files, result, result["builds"][0], 1, guard)
    print(json.dumps({"web_runtime": web_runtime, "source": result["source_sha256"], "checks": result["checks"]}))
