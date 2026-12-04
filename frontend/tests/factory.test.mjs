import assert from "node:assert/strict";
import test from "node:test";
import { canDownload, dependencyLayers, eligibility, laneFor, projectPath, waitingForWorker } from "../src/app/factory/types.ts";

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
