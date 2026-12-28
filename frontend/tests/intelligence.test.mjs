import assert from "node:assert/strict";
import test from "node:test";
import { allowedActions, conversationModel, displayModelName, isRecordId, linkedRecord, taskPath, taskRequest, verificationSummary,
  workflowLink } from "../src/lib/intelligence.ts";

const draft = { prompt: "Explain transformers.", project_id: null, search_mode: "off",
  platforms: ["web"], tool_id: null, inputs: {} };
const planned = { id: "8ef84aa2-f47e-45cf-8b76-5288313cbce3", workflow: "chat", status: "planned" };
const path = "/api/intelligence/tasks/" + planned.id;

test("preview cannot set the workflow, model, permissions, approval or task state", () => {
  const request = taskRequest("preview", { ...draft, model_profile: "other", workflow: "factory",
    permissions: ["execute"], approved: true, status: "running" }, null);
  assert.equal(request.path, "/api/intelligence/tasks");
  assert.equal(request.init.method, "POST");
  assert.deepEqual(JSON.parse(request.init.body), draft);
  assert.equal(taskRequest("preview", { ...draft, prompt: "  " }, null), null);
  assert.equal(taskRequest("preview", draft, planned), null);
});

test("preview carries the selected project and reviewed Lab input values only in the body", () => {
  const calculation = { ...draft, prompt: "Calculate resistor power.", project_id: "my_project",
    tool_id: "dc_resistor", inputs: { first: "2 mA", second: "4.7 kΩ" } };
  const request = taskRequest("preview", calculation, null);
  assert.deepEqual(JSON.parse(request.init.body), calculation);
  assert.equal(request.path, "/api/intelligence/tasks");
});

test("refresh is read-only and dispatch requires the in-memory prompt and a planned task", () => {
  assert.deepEqual(taskRequest("refresh", draft, planned), { path, init: { method: "GET" } });
  assert.deepEqual(taskRequest("dispatch", draft, planned), {
    path: path + "/dispatch", init: { method: "POST", body: JSON.stringify({ prompt: draft.prompt }) },
  });
  assert.equal(taskRequest("dispatch", { ...draft, prompt: "" }, planned), null);
  assert.equal(taskRequest("dispatch", draft, null), null);
  for (const status of ["queued", "running", "awaiting_approval", "blocked", "completed", "cancelled",
    "unsupported", "failed", "paused", "unknown"]) {
    assert.equal(taskRequest("dispatch", draft, { ...planned, status }), null);
  }
});

test("cancellation never approves work or attempts to stop a claimed Lab calculation", () => {
  for (const status of ["planned", "queued", "running", "awaiting_approval"]) {
    assert.deepEqual(taskRequest("cancel", draft, { ...planned, status }), {
      path: path + "/cancel", init: { method: "POST" },
    });
  }
  for (const status of ["blocked", "completed", "cancelled", "unsupported", "failed", "paused", "unknown"]) {
    assert.equal(allowedActions({ ...planned, status }, draft.prompt).cancel, false);
  }
  for (const workflow of ["simulation", "engineering"]) {
    const running = { ...planned, workflow, status: "running" };
    assert.equal(taskRequest("cancel", draft, running), null);
    assert.equal(taskRequest("approve", draft, { ...running, status: "awaiting_approval" }), null);
  }
});

test("links are limited to the exact workflow and record IDs", () => {
  const run = { project_id: "project-1", run_id: "run-2", conversation_id: "thread-3" };
  for (const workflow of ["chat", "code", "research"]) {
    assert.equal(workflowLink({ ...run, workflow }).href, "/?conversation=thread-3");
  }
  assert.equal(workflowLink({ ...run, workflow: "factory" }).href, "/factory?project=project-1&run=run-2");
  for (const workflow of ["engineering", "simulation"]) {
    assert.equal(workflowLink({ ...run, workflow }).href, "/lab?project=project-1&run=run-2");
  }
  for (const workflow of ["robotics", "os", "aerospace", "training", "unknown"]) {
    assert.equal(workflowLink({ ...run, workflow }), null);
  }
  for (const run_id of ["new", "catalog"]) assert.equal(workflowLink({ ...run, workflow: "factory", run_id }), null);
  assert.equal(taskPath(planned.id), path);
  for (const id of [null, true, 42, ["record"], "", "..", ".", "x/approve", "%2e", "x?run=bad", "p&mode=other", "a".repeat(37)]) {
    assert.equal(isRecordId(id), false);
    assert.throws(() => taskPath(id));
    assert.equal(workflowLink({ ...run, workflow: "chat", conversation_id: id }), null);
    assert.equal(workflowLink({ ...run, workflow: "factory", project_id: id }), null);
    assert.equal(workflowLink({ ...run, workflow: "simulation", run_id: id }), null);
  }
});

test("conversation follow-ups can select only models in the current workspace catalogue", () => {
  const available = [{ id: "default" }, { id: "permitted" }];
  assert.equal(conversationModel("permitted", available), "permitted");
  assert.equal(conversationModel("gateway-only", available), "default");
  assert.equal(conversationModel("gateway-only", []), "");
});

test("an unavailable Lab deep link never selects another approval by default", () => {
  const records = [{ id: "latest" }, { id: "chosen" }];
  assert.equal(linkedRecord(records, null), records[0]);
  assert.equal(linkedRecord(records, "chosen"), records[1]);
  assert.equal(linkedRecord(records, "foreign"), null);
  assert.equal(linkedRecord(records, ""), null);
});

test("only explicit evidence supports a passing claim and citation matches have limited scope", () => {
  assert.match(verificationSummary({ kind: "build", passed: true }), /passed/);
  assert.match(verificationSummary({ kind: "lab", passed: false }), /failed/);
  assert.match(verificationSummary({ kind: "message", passed: null }), /unverified/);
  assert.match(verificationSummary({ kind: "citations", passed: true }), /Claims still need review/);
  assert.match(verificationSummary({ kind: "citations", passed: false }), /No verified citations/);
  assert.doesNotMatch(verificationSummary({ kind: "none", passed: null }), /passed/);
});

// The label is presentation-only; model IDs used for selection and provenance stay unchanged.
test("old native and safety labels display the current brand without renaming external models", () => {
  assert.equal(displayModelName("Medha", "native"), "Nivaru");
  assert.equal(displayModelName("Nivo", "native"), "Nivaru");
  assert.equal(displayModelName("medha-native", "native"), "Nivaru");
  assert.equal(displayModelName("Medha safety", "safety"), "Nivaru safety");
  assert.equal(displayModelName("Nivo safety", "safety"), "Nivaru safety");
  assert.equal(displayModelName("Medha", "openai-compatible"), "Medha");
  assert.equal(displayModelName("Medha", undefined), "Medha");
  assert.equal(displayModelName("qwen2.5", "native"), "qwen2.5");
});
