import assert from "node:assert/strict";
import test from "node:test";
import {
  buildToolPermissions, parseToolCatalog, retainAvailableTools, selectTool,
} from "../src/lib/agent-tools.ts";

const catalog = [
  { name: "evidence_search", description: "Search project evidence.", risk: "read", permission: "project_read", available: true },
  { name: "memory_write", description: "Save a memory.", risk: "write", permission: "memory_write", available: true },
  { name: "run_python", description: "Run Python in the sandbox.", risk: "execute", permission: "sandbox_execute", available: true },
  { name: "web_search", description: "Search public web sources.", risk: "network", permission: "web_access", available: true },
  { name: "run_node", description: "Run Node in the sandbox.", risk: "execute", permission: "sandbox_execute", available: false },
];

test("a valid tool catalog exposes only the reviewable metadata", () => {
  const source = catalog.map((tool) => ({ ...tool, provider_state: { encrypted_content: "synthetic internal data" } }));
  const parsed = parseToolCatalog({ tools: source });
  assert.deepEqual(parsed, catalog);
  source[0].available = false;
  assert.equal(parsed[0].available, true);
});

test("an empty tool catalog and empty selection grant no permissions", () => {
  assert.deepEqual(parseToolCatalog({ tools: [] }), []);
  assert.deepEqual(buildToolPermissions([], [], []), { tool_allowlist: [], preapproved_tools: [] });
  assert.deepEqual(buildToolPermissions([], [], catalog), { tool_allowlist: [], preapproved_tools: [] });
});

test("malformed catalogs, duplicate names, and unsupported risk levels fail closed", () => {
  for (const value of [
    null, [], {}, { tools: "all" }, { tools: [null] }, { tools: [[]] },
    { tools: [catalog[0], catalog[0]] },
    ...[
      { name: "../../run_shell" }, { name: "RunPython" }, { name: "x".repeat(65) },
      { description: null }, { permission: "" }, { permission: true },
      { available: "true" }, { risk: "administrator" },
    ].map((changes) => ({ tools: [{ ...catalog[0], ...changes }] })),
  ]) assert.throws(() => parseToolCatalog(value), /tool catalog/);
});

test("run permissions contain only selected tools and explicit preapprovals", () => {
  const selected = ["web_search", "run_python", "evidence_search", "run_python"];
  const preapproved = ["web_search", "web_search"];
  assert.deepEqual(buildToolPermissions(selected, preapproved, catalog), {
    tool_allowlist: ["evidence_search", "run_python", "web_search"], preapproved_tools: ["web_search"],
  });
  assert.deepEqual(selected, ["web_search", "run_python", "evidence_search", "run_python"]);
  assert.deepEqual(preapproved, ["web_search", "web_search"]);
});

test("unknown and unavailable tools cannot be selected or preapproved", () => {
  for (const name of ["run_shell", "run_node", "constructor", "__proto__"]) {
    assert.throws(() => buildToolPermissions([name], [], catalog));
    assert.throws(() => buildToolPermissions([name], [name], catalog));
  }
  assert.throws(() => buildToolPermissions([], ["run_python"], catalog), /only for selected/);
  assert.throws(() => buildToolPermissions(["run_python"], ["web_search"], catalog), /only for selected/);
});

test("preapproval controls support execution and network tools only", () => {
  for (const name of ["run_python", "web_search"]) {
    assert.deepEqual(buildToolPermissions([name], [name], catalog), { tool_allowlist: [name], preapproved_tools: [name] });
  }
  for (const name of ["evidence_search", "memory_write"]) {
    assert.throws(() => buildToolPermissions([name], [name], catalog), /execution and network/);
  }
  assert.throws(() => buildToolPermissions(["run_python"], ["run_python"], [{ ...catalog[2], risk: "administrator" }]), /unsupported entry/);
});

test("invalid and oversized selection arrays cannot reach the run request", () => {
  for (const selected of [null, "all", [null], [123], ["run_python; env"], Array(65).fill("run_python")]) {
    assert.throws(() => buildToolPermissions(selected, [], catalog), /up to 64/);
  }
  for (const preapproved of [null, "all", [null], Array(65).fill("run_python")]) {
    assert.throws(() => buildToolPermissions(["run_python"], preapproved, catalog), /up to 64/);
  }
});

test("removing a tool revokes preapproval, and reselecting it requires a new opt-in", () => {
  const original = buildToolPermissions(["run_python", "web_search"], ["run_python", "web_search"], catalog);
  const removed = selectTool(original, "run_python", false, catalog);
  assert.deepEqual(removed, { tool_allowlist: ["web_search"], preapproved_tools: ["web_search"] });
  const restored = selectTool(removed, "run_python", true, catalog);
  assert.deepEqual(restored, { tool_allowlist: ["run_python", "web_search"], preapproved_tools: ["web_search"] });
  assert.deepEqual(original.preapproved_tools, ["run_python", "web_search"]);
});

test("catalog refresh revokes unavailable tools and cannot broaden prior permissions", () => {
  const original = buildToolPermissions(["run_python", "web_search"], ["run_python", "web_search"], catalog);
  const refreshed = catalog.filter((tool) => tool.name !== "web_search").map((tool) => ({ ...tool, available: tool.name === "run_python" ? false : true }));
  assert.deepEqual(retainAvailableTools(original, refreshed), { tool_allowlist: [], preapproved_tools: [] });
  assert.deepEqual(retainAvailableTools({ tool_allowlist: [], preapproved_tools: [] }, catalog), { tool_allowlist: [], preapproved_tools: [] });
});

test("catalog refresh revokes preapproval when a tool's risk no longer supports it", () => {
  const original = buildToolPermissions(["run_python"], ["run_python"], catalog);
  const refreshed = catalog.map((tool) => tool.name === "run_python" ? { ...tool, risk: "write" } : tool);
  assert.deepEqual(retainAvailableTools(original, refreshed), { tool_allowlist: ["run_python"], preapproved_tools: [] });
});
