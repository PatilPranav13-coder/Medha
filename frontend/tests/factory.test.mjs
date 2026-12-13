import assert from "node:assert/strict";
import test from "node:test";
import { canDownload, checkMeasurements, dependencyLayers, eligibility, eventCursor, isRunId, laneFor, projectPath,
  reportAvailable, runtimeHelp, versionPath, waitingForWorker, webRuntime } from "../src/app/factory/types.ts";

test("platform downloads require both passing verification and a stored artifact", () => {
  assert.equal(canDownload({ platform: "ios", status: "unavailable", downloadable: true }), false);
  assert.equal(canDownload({ platform: "web", status: "passed" }), false);
  assert.equal(canDownload({ platform: "android", status: "passed", downloadable: true }), true);
  assert.equal(canDownload(undefined), false);
});

test("the dependency diagram places parallel work in the same stage", () => {
  const nodes = [
    { id: "test", dependencies: ["api", "ui"] }, { id: "api", dependencies: ["contract"] },
    { id: "contract", dependencies: [] }, { id: "ui", dependencies: ["contract"] },
  ];
  assert.deepEqual(dependencyLayers(nodes).map(layer => layer.map(task => task.id)),
    [["contract"], ["api", "ui"], ["test"]]);
  assert.deepEqual(dependencyLayers([{ id: "x", dependencies: ["x"] }]).flat().map(task => task.id), ["x"]);
});

test("approval is shown only when the orchestrator awaits an owner choice", () => {
  assert.equal(eligibility("planning").approve, false);
  assert.equal(eligibility("awaiting_approval").approve, true);
  assert.equal(eligibility("blocked").retry, true);
  assert.equal(laneFor("blocked"), "Blocked");
  assert.equal(projectPath("one/two"), "/api/projects/one%2Ftwo/factory");
});

test("worker wait messages reflect known recent heartbeats for the current phase", () => {
  const workers = { coordinator: { online: 0 }, builder: { online: 1 } };
  assert.equal(waitingForWorker("queued", workers), "Waiting for a coordinator");
  assert.equal(waitingForWorker("verifying", workers), null);
  assert.equal(waitingForWorker("verifying", { ...workers, builder: { online: 0 } }), "Waiting for a build worker");
  assert.equal(waitingForWorker("completed", workers), null);
  assert.equal(waitingForWorker("queued"), null);
});

test("web runtime selection preserves the Python API option and excludes native-only targets", () => {
  assert.deepEqual(webRuntime(["web"], "typescript"), { web_runtime: "typescript" });
  assert.deepEqual(webRuntime(["web", "android"], "node_server"), { web_runtime: "node_server" });
  assert.deepEqual(webRuntime(["ios"], "node_server"), {});
  assert.deepEqual(webRuntime(["web"], "auto"), {});
  assert.deepEqual(webRuntime(["web"], "unrecognised"), {});
  assert.deepEqual(webRuntime(["web"], "__proto__"), {});
});

test("runtime hints distinguish the TypeScript client compiler from Node application support", () => {
  const mixed = { builder: { runtimes: ["node_web@1", "python_app@1"] } };
  const node = { builder: { runtimes: ["node_server@1"] } };
  assert.match(runtimeHelp("node_server", mixed), /needs a compatible/);
  assert.match(runtimeHelp("typescript", mixed), /both test suites/);
  assert.match(runtimeHelp("node_server", node), /Chromium/);
  assert.match(runtimeHelp("typescript", node), /needs a compatible/);
  assert.doesNotMatch(runtimeHelp("node_server"), /verified|passed/i);
});

test("pause keeps approval independent and resume applies only to paused runs", () => {
  for (const status of ["planning", "verifying", "queued", "running"]) {
    assert.equal(eligibility(status).pause, true);
    assert.equal(eligibility(status).resume, false);
  }
  assert.equal(eligibility("awaiting_approval").pause, false);
  assert.equal(eligibility("paused").approve, false);
  assert.equal(eligibility("paused").resume, true);
  assert.equal(eligibility("paused").revise, false);
  assert.equal(eligibility("completed").resume, false);
});

test("reports need a recorded source digest and attempt paths encode the identifier", () => {
  assert.equal(reportAvailable("a".repeat(64)), true);
  assert.equal(reportAvailable("invalid"), false);
  assert.equal(reportAvailable(undefined), false);
  assert.equal(versionPath("att/x?z#1", "source"), "/attempts/att%2Fx%3Fz%231/source");
  assert.equal(versionPath("attempt-2", "report"), "/attempts/attempt-2/report");
  assert.equal(versionPath("..", "source"), null);
});

test("run deep links cannot point to a parent or sibling endpoint", () => {
  assert.equal(isRunId("072ad871-a358-4111-8863-8d14644774a1"), true);
  for (const id of ["", ".", "..", "/", "catalog", "../catalog", "new", "%2E", "x?debug=true"]) {
    assert.equal(isRunId(id), false);
  }
});

test("event stream resumes after the last committed event", () => {
  assert.equal(eventCursor([{ id: 4 }, { id: "5" }]), 5);
  assert.equal(eventCursor([]), 0);
  assert.equal(eventCursor([{ id: "1&other=3" }]), 0);
  assert.equal(eventCursor([{ id: 2 ** 56 }]), 0);
});

test("verification displays only measured values and keeps zeroes", () => {
  assert.equal(checkMeasurements({ name: "Tests", status: "failed" }), "");
  assert.equal(checkMeasurements({ compiler: "tsc", version: "5.9.3", exit_code: 0, seconds: 0.01 }),
    "tsc 5.9.3 · Exit 0 · 0.01 s");
  assert.equal(checkMeasurements({ counts: { passed: 0, total: 2 } }), "0 / 2 tests passed");
  assert.equal(checkMeasurements({ browser_version: "133.0", stage_seconds: 1 }), "Stage 1 s · Chromium 133.0");
});
