"""The Docker acceptance check executes this candidate only on the isolated worker."""
from __future__ import annotations

import asyncio
import json
import os

import pytest

from app.factory import node_build
from app.factory.builds import source_digest, source_zip
from app.factory.node_contract import NODE, managed_files
from app.sandbox import runner as sandbox
from app.sandbox.checks import COUNT_FIELDS

IMAGE_ID = "sha256:" + "a" * 64
APP = {
    **managed_files(),
    "server.ts": """import { createServer } from "node:http";
import { readFileSync } from "node:fs";
import { matches } from "./catalog";
createServer((request, response) => {
  if (request.url === "/") {
    response.writeHead(200, {"Content-Type":"text/html"});
    response.end(readFileSync("index.html"));
    return;
  }
  response.writeHead(200, {"Content-Type":"application/json"});
  response.end(JSON.stringify(request.url === "/api/health" ? {ok:true} : matches("Hill")));
}).listen(8080, "127.0.0.1");
""",
    "catalog.ts": """export function matches(query: string): string[] {
  return ["Hill station", "Seaside"].filter(name => name.includes(query));
}
""",
    "index.html": """<!doctype html><title>Travel search</title>
<button data-medha-action>Hills</button><output data-medha-result></output>
<script>
document.querySelector("button").onclick = async () => {
  const response = await fetch("/api/search");
  document.querySelector("output").textContent = (await response.json()).join(", ");
};
</script>
""",
    "tests/catalog.test.ts": """import test from "node:test";
import assert from "node:assert/strict";
import { matches } from "../catalog";
import { readFileSync, writeFileSync } from "node:fs";
test("filters destinations", () => {
  assert.deepEqual(matches("Hill"), ["Hill station"]);
  assert.deepEqual(matches("Bogus"), []);
  assert.equal(process.getuid!(), 65534);
  assert.throws(() => readFileSync("/var/run/docker.sock"));
  assert.equal(process.env.MEDHA_AUTH_SECRET, undefined);
  assert.throws(() => readFileSync("/proc/1/environ"));
  assert.throws(() => writeFileSync("/opt/medha/browser.cjs", ""));
  // A test must be unable to influence the later browser measurement.
  writeFileSync("index.html", "<title>tampered</title>");
});
""",
}


class FakeWorker:
    def __init__(self, stage="tests", **changes):
        self.stage, self.changes = stage, changes
        self.calls = []

    async def run(self, language, files, command, limits, **options):
        assert language == "node_web" and files == APP and limits == NODE.limits
        assert options == {"discard_changes": True, "image_id": IMAGE_ID}
        stage, = command
        self.calls.append(stage)
        data = dict(stage=stage, typescript="5.9.3", node="24.22.3", compiler_exit=0,
                    compile_ms=12, output_sha256="8" * 64)
        if stage == "tests":
            counts = dict.fromkeys(COUNT_FIELDS, 0)
            counts.update(total=1, passed=1, status="pass")
            data["tests"] = counts
        else:
            data.update(startup_ms=10, api=True, browser_version="HeadlessChrome/151.0.0.0")
        if stage == self.stage:
            data.update(self.changes)
        return sandbox.SandboxResult(0, stdout=json.dumps(data), resource_use={"image_id": IMAGE_ID})


def verify(files, runner):
    return asyncio.run(node_build.verify_node(files, source_zip(files), runner))


def test_factory_commands_are_private_image_bound_and_offline(monkeypatch):
    monkeypatch.setenv("MEDHA_NODE_WEB_IMAGE_ID", IMAGE_ID)
    runner = sandbox.DockerRunner()
    with pytest.raises(ValueError):
        sandbox.validate_command("node_web", ["browser"])
    for command in [["node", "server.js"], ["npm", "install"], ["browser", "--help"]]:
        result = asyncio.run(runner.run("node_web", {}, command, NODE.limits, discard_changes=True))
        assert result.error_code == "invalid_request"
    assert asyncio.run(runner.run("node_web", {}, ["tests"], NODE.limits)).error_code == "invalid_request"
    image, helper = sandbox._runtime("node_web")
    args = runner._launch_args("example", image, helper, NODE.limits, browser=True)
    assert image == IMAGE_ID and IMAGE_ID in args and NODE.image not in args
    assert {"--network=none", "--pull=never", "--ipc=none", "--user=65534:65534", "--cap-drop=ALL",
            "--read-only", "--security-opt=no-new-privileges", "--pids-limit=128", "--memory=1024m",
            "--memory-swap=1024m", "--cpus=1.0"} <= set(args)
    assert not any("--volume" in arg or "--mount" in arg or "docker.sock" in arg for arg in args)
    assert sum("noexec,nosuid,nodev" in arg for arg in args) == 2
    assert "fsize=16777216:16777216" in args
    assert any(arg.startswith("/tmp:rw,noexec,nosuid,nodev,size=100663296,") for arg in args)
    ordinary = runner._launch_args("example", image, helper, NODE.limits)
    assert "fsize=1048576:1048576" in ordinary
    assert not any(arg.startswith("/tmp:") for arg in ordinary)


@pytest.mark.parametrize(("stage", "signal", "expected"), [
    ("launch", "SIGXFSZ", "unavailable"), ("target", None, "unavailable"),
    ("controls", None, "failed"), ("result", None, "failed"), ("private", "private", "failed"),
])
def test_browser_diagnostics_are_bounded_and_do_not_repair_infrastructure(monkeypatch, stage, signal, expected):
    monkeypatch.setenv("MEDHA_NODE_WEB_IMAGE_ID", IMAGE_ID)
    worker = FakeWorker(stage="browser", browser_version=None, browser_stage=stage, browser_signal=signal)
    checks, build = verify(APP, worker)
    assert build["status"] == expected
    assert "private" not in json.dumps(checks)
    assert (checks[-1]["error"]["category"] == "infrastructure") == (expected == "unavailable")


@pytest.mark.parametrize("pin", ["", "latest", "sha256:abc", "registry/x@" + IMAGE_ID])
def test_absent_or_mutable_toolchain_cannot_run(monkeypatch, pin):
    monkeypatch.setenv("MEDHA_NODE_WEB_IMAGE_ID", pin)
    assert not asyncio.run(node_build.node_web_health())["available"]
    worker = FakeWorker()
    assert verify(APP, worker)[1]["status"] == "unavailable"
    assert not worker.calls


def test_fresh_stages_bind_evidence_to_source(monkeypatch):
    monkeypatch.setenv("MEDHA_NODE_WEB_IMAGE_ID", IMAGE_ID)
    worker = FakeWorker()
    checks, build = verify(APP, worker)
    assert worker.calls == ["tests", "browser"]
    assert [item["name"] for item in checks] == [
        "TypeScript compilation", "Node tests", "HTTP startup", "API health", "Chromium interaction",
    ]
    assert all(item["status"] == "passed" for item in checks)
    assert build["source_sha256"] == build["sha256"] == source_digest(source_zip(APP))
    assert build["image_id"] == IMAGE_ID and build["images"] == {NODE.selector: IMAGE_ID}
    worker.calls.clear()
    for field in ("package.json", "package-lock.json", "tsconfig.json", ".npmrc", "dist/server.js", "node_modules/a.js"):
        assert verify({**APP, field: "{}"}, worker)[1]["status"] == "failed"
    assert not worker.calls


@pytest.mark.parametrize(("stage", "changes"), [
    ("tests", {"tests": {"total": 1, "passed": 1, "status": "pass"}}),
    ("tests", {"typescript": "wrong"}), ("tests", {"compiler_exit": False}),
    ("browser", {"output_sha256": "9" * 64}), ("browser", {"api": 1}),
    ("browser", {"browser_version": "passed"}), ("browser", {"startup_ms": -1}),
])
def test_unmeasured_or_mismatched_evidence_never_passes(monkeypatch, stage, changes):
    monkeypatch.setenv("MEDHA_NODE_WEB_IMAGE_ID", IMAGE_ID)
    checks, build = verify(APP, FakeWorker(stage, **changes))
    assert build["status"] in {"failed", "unavailable"} and "filename" not in build
    assert checks[-1]["status"] == build["status"]


def test_safe_compiler_location_only(monkeypatch):
    monkeypatch.setenv("MEDHA_NODE_WEB_IMAGE_ID", IMAGE_ID)
    for path in ("catalog.ts", "nonexistent.ts"):
        worker = FakeWorker(compiler_exit=1, diagnostic=[path, "2", "3", "TS2322"], raw="private text")
        checks, build = verify(APP, worker)
        error = checks[-1]["error"]
        assert error["category"] == "compilation"
        if path == "catalog.ts":
            assert error["locations"] == [{"path": path, "line": 2, "column": 3, "code": 2322}]
        else:
            assert not error["locations"]
        assert ("catalog.ts(2,3) TS2322" in build["detail"]) == (path == "catalog.ts")
        assert "private text" not in str(build)
        assert worker.calls == ["tests"]


def test_worker_must_attest_the_exact_operator_image(monkeypatch):
    monkeypatch.setenv("MEDHA_NODE_WEB_IMAGE_ID", IMAGE_ID)

    class UnexpectedImage(FakeWorker):
        async def run(self, *args, **kwargs):
            result = await super().run(*args, **kwargs)
            result.resource_use["image_id"] = "sha256:" + "f" * 64
            return result

    checks, build = verify(APP, UnexpectedImage())
    assert build["status"] == "unavailable" and "filename" not in build
    assert checks[-1]["error"]["category"] == "infrastructure"


def test_progress_reflects_actual_stages_and_cancellation_stops_before_web(monkeypatch):
    monkeypatch.setenv("MEDHA_NODE_WEB_IMAGE_ID", IMAGE_ID)
    events = []
    worker = FakeWorker()
    checks, build = asyncio.run(node_build.verify_node(APP, source_zip(APP), worker, progress=events.append))
    assert build["status"] == "passed"
    assert events == [check["name"] for check in checks]

    def cancel(stage):
        if stage == "HTTP startup":
            raise asyncio.CancelledError

    worker.calls.clear()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(node_build.verify_node(APP, source_zip(APP), worker, progress=cancel))
    assert worker.calls == ["tests"]


@pytest.mark.parametrize(("reason", "category"), [
    ("timeout", "resource"), ("output_limit", "resource"), ("cancelled", "infrastructure"),
])
def test_worker_limits_prevent_publication(monkeypatch, reason, category):
    monkeypatch.setenv("MEDHA_NODE_WEB_IMAGE_ID", IMAGE_ID)

    class FailedWorker(FakeWorker):
        async def run(self, *args, **kwargs):
            return sandbox.SandboxResult(125, resource_use={"image_id": IMAGE_ID}, error_code=reason)

    checks, build = verify(APP, FailedWorker())
    assert build["status"] != "passed" and "filename" not in build
    assert checks[-1]["error"]["category"] == category


def test_real_node_worker_compiles_tests_and_clicks_only_the_original_page():
    runner = sandbox.DockerRunner(docker_host=node_build.settings.sandbox_docker_host)
    if not asyncio.run(runner.available("node_web")):
        message = "Requires the reviewed Node web image ID and Linux Docker with enforced resource limits."
        if os.getenv("MEDHA_REQUIRE_AGENT_DOCKER_TESTS") == "1":
            pytest.fail(message)
        pytest.skip(message)
    broken = {**APP, "catalog.ts": APP["catalog.ts"] + 'const wrong: number = "bad";'}
    checks, build = verify(broken, runner)
    assert build["status"] == "failed" and "TS2322" in checks[-1]["detail"], checks
    static = {**APP, "index.html": APP["index.html"].split("<script>")[0]}
    checks, build = verify(static, runner)
    assert checks[-1]["name"] == "Chromium interaction" and build["status"] == "failed", checks
    assert "stopped at result" in checks[-1]["detail"], checks[-1]
    checks, build = verify(APP, runner)
    assert build["status"] == "passed", checks
    assert checks[1]["counts"]["passed"] == 1 and checks[-1]["browser_version"]
    print(json.dumps({"checks": checks, "build": build}, sort_keys=True))
