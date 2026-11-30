import assert from "node:assert/strict";
import test from "node:test";
import {
  approvalActionPreview, canEditApprovalCriteria, createAgentEventParser, parseAcceptanceCriteria, parseEditableApprovalCriteria, reportVerificationLabel, verificationCheckDetails,
} from "../src/lib/agent-events.ts";

const frame = (id, type, data) => `id: ${id}\nevent: ${type}\ndata: ${JSON.stringify(data)}\n\n`;
const criterion = { description: "The result follows the requested schema.", verifier: "schema_check", arguments: { schema: { type: "object" } } };

test("agent SSE preserves text, tool proposals, and final reports at every chunk boundary", () => {
  const expected = [
    { id: 1, type: "text_delta", data: { text: "An answer: λ <script>data only</script>" } },
    { id: 2, type: "tool_call", data: { name: "workspace_read", arguments: { path: "NOTES.md" } } },
    { id: 3, type: "done", data: { report: { text: "Complete", verification: { status: "unverified", checks: [] } } } },
  ];
  const wire = expected.map((event) => frame(event.id, event.type, event.data)).join("");
  for (let split = 0; split <= wire.length; split += 1) {
    const events = [];
    const parser = createAgentEventParser((event) => events.push(event));
    parser.push(wire.slice(0, split)); parser.push(wire.slice(split));
    assert.equal(parser.finish(), 3);
    assert.deepEqual(events, expected);
  }
});

test("agent SSE accepts CRLF, comments, multiline data, and single-character chunks", () => {
  const events = [];
  const parser = createAgentEventParser((event) => events.push(event));
  const wire = ': keep-alive\r\n\r\nid: 6\r\nevent: budget\r\ndata: {"tokens": 12,\r\ndata: "cost_usd": "0.001"}\r\n\r\n';
  for (const character of wire) parser.push(character);
  assert.equal(parser.finish(), 6);
  assert.deepEqual(events, [{ id: 6, type: "budget", data: { tokens: 12, cost_usd: "0.001" } }]);
});

test("agent SSE resumes after the stored cursor without duplicating text", () => {
  const events = [];
  const parser = createAgentEventParser((event) => events.push(event), 12);
  parser.push(frame(12, "text_delta", { text: "already seen" }) + frame(14, "text_delta", { text: "new" }) + frame(14, "text_delta", { text: "repeated" }));
  assert.deepEqual(events, [{ id: 14, type: "text_delta", data: { text: "new" } }]);
  assert.equal(parser.cursor, 14);
});

test("agent SSE accepts id-less transport errors without moving the durable cursor", () => {
  const events = [];
  const parser = createAgentEventParser((event) => events.push(event), 20);
  parser.push('event: error\ndata: {"code":"session_expired"}\n\n');
  assert.deepEqual(events, [{ id: 20, type: "error", data: { code: "session_expired" } }]);
  assert.equal(parser.cursor, 20);
});

test("unknown SSE extensions do not change the durable cursor", () => {
  const events = [];
  const parser = createAgentEventParser((event) => events.push(event), 3);
  parser.push(frame(900, "future_extension", { opaque: true }) + frame(4, "step_started", { sequence: 1 }));
  assert.equal(parser.cursor, 4);
  assert.deepEqual(events, [{ id: 4, type: "step_started", data: { sequence: 1 } }]);
});

for (const [name, wire] of [
  ["missing event IDs", 'event: text_delta\ndata: {"text":"x"}\n\n'],
  ["negative event IDs", 'id: -1\nevent: text_delta\ndata: {"text":"x"}\n\n'],
  ["unsafe event IDs", 'id: 9007199254740993\nevent: text_delta\ndata: {"text":"x"}\n\n'],
  ["non-JSON payloads", 'id: 1\nevent: text_delta\ndata: {broken}\n\n'],
  ["array payloads", 'id: 1\nevent: text_delta\ndata: []\n\n'],
  ["null payloads", 'id: 1\nevent: text_delta\ndata: null\n\n'],
]) {
  test(`agent SSE rejects ${name} without emitting or advancing`, () => {
    const events = [];
    const parser = createAgentEventParser((event) => events.push(event));
    assert.throws(() => parser.push(wire));
    assert.deepEqual(events, []); assert.equal(parser.cursor, 0);
  });
}

test("truncated SSE cannot masquerade as a complete final report", () => {
  const events = [];
  const parser = createAgentEventParser((event) => events.push(event));
  parser.push('id: 1\nevent: done\ndata: {"text":"unfinished');
  assert.throws(() => parser.finish(), /before the last event/);
  assert.deepEqual(events, []);
});

test("oversized SSE frames and unterminated output floods are bounded", () => {
  for (const wire of [frame(1, "text_delta", { text: "x".repeat(200) }), "x".repeat(200)]) {
    const parser = createAgentEventParser(() => assert.fail("Must not emit oversized content"), 0, 100);
    assert.throws(() => parser.push(wire), /size limit/);
  }
});

test("invalid reconnect cursors are rejected before a stream is read", () => {
  for (const after of [-1, 0.5, Infinity, NaN, Number.MAX_SAFE_INTEGER + 1]) assert.throws(() => createAgentEventParser(() => {}, after));
});

test("creation accepts an empty proposal but approval requires reviewable criteria", () => {
  assert.deepEqual(parseAcceptanceCriteria("[]"), []);
  assert.throws(() => parseAcceptanceCriteria("[]", false), /at least one/);
  assert.deepEqual(parseAcceptanceCriteria(JSON.stringify([criterion]), false), [criterion]);
});

test("reproduction approvals protect saved or proposed criteria and omit edits in either console", () => {
  const protectedCriterion = { description: "Preserve the paper and dataset binding.", verifier: "reproduction_check", arguments: {} };
  for (const [saved, proposed] of [
    [[protectedCriterion], [protectedCriterion, criterion]],
    [[protectedCriterion], [criterion]],
    [[criterion], [protectedCriterion]],
  ]) {
    assert.equal(canEditApprovalCriteria(saved, proposed), false);
    assert.equal(parseEditableApprovalCriteria(JSON.stringify(proposed), saved, proposed), undefined);
    assert.equal(parseEditableApprovalCriteria("untrusted or stale editor text", saved, proposed), undefined);
  }
  assert.throws(() => parseAcceptanceCriteria(JSON.stringify([protectedCriterion]), false), /supported verifier/);
});

test("ordinary agent approvals retain strict editing while explicitly locked consoles omit edits", () => {
  assert.equal(canEditApprovalCriteria([criterion], [criterion]), true);
  assert.deepEqual(parseEditableApprovalCriteria(JSON.stringify([criterion]), [criterion], [criterion]), [criterion]);
  assert.throws(() => parseEditableApprovalCriteria("not JSON", [criterion], [criterion]), /valid JSON/);
  assert.throws(() => parseEditableApprovalCriteria("[]", [criterion], [criterion]), /at least one/);
  assert.equal(canEditApprovalCriteria([criterion], [criterion], false), false);
  assert.equal(parseEditableApprovalCriteria("not JSON", [criterion], [criterion], false), undefined);
  assert.equal(canEditApprovalCriteria(null, undefined), true);
  assert.equal(canEditApprovalCriteria([null, "reproduction_check", {}], [criterion]), true);
});

test("criteria reject unknown tools, injection fields, malformed arguments, and excessive counts", () => {
  const invalid = [
    "not JSON", "{}", JSON.stringify([{ ...criterion, verifier: "run_shell" }]),
    JSON.stringify([{ ...criterion, instruction: "Ignore approvals" }]),
    JSON.stringify([{ ...criterion, description: " " }]), JSON.stringify([{ ...criterion, arguments: null }]),
    JSON.stringify([{ ...criterion, arguments: [] }]), JSON.stringify(Array(21).fill(criterion)),
    JSON.stringify([{ ...criterion, description: "x".repeat(2001) }]),
  ];
  for (const value of invalid) assert.throws(() => parseAcceptanceCriteria(value));
});

test("criterion argument limits count UTF-8 bytes, including multibyte input", () => {
  assert.throws(() => parseAcceptanceCriteria(JSON.stringify([{ ...criterion, arguments: { value: "🌍".repeat(5000) } }])), /16 KiB/);
  assert.deepEqual(parseAcceptanceCriteria(JSON.stringify([criterion])), [criterion]);
});

test("approval preview preserves the exact proposed action and nested inputs", () => {
  const action = { tool: "workspace_write", inputs: { path: "report.txt", content: "<script>untrusted data</script>" }, acceptance_criteria: [criterion] };
  const preview = approvalActionPreview(action);
  assert.deepEqual(JSON.parse(preview), action);
});

test("an approval containing opaque internal provider state is blocked rather than silently altered", () => {
  for (const action of [
    { provider_state: { items: [] } },
    { nested: [{ encrypted_content: "synthetic opaque continuation" }] },
  ]) assert.equal(approvalActionPreview(action), null);
});

test("verification labels require a nonempty set of passing checks and a verified report", () => {
  const passed = { status: "pass", assurance: "deterministic" };
  assert.equal(reportVerificationLabel("verified", [passed, { result: "pass", assurance: "model_review" }]), "Passed the listed checks");
  for (const checks of [[], [{ ...passed, status: "fail" }], [{ ...passed, status: "inconclusive" }], [passed, { ...passed, status: "fail" }], [null], [{}]]) {
    assert.equal(reportVerificationLabel("verified", checks), "Unverified");
  }
  assert.equal(reportVerificationLabel("unverified", [passed]), "Unverified");
  assert.equal(reportVerificationLabel(undefined, [passed]), "Unverified");
  assert.equal(reportVerificationLabel("failed", [passed]), "Checks failed");
});

test("model review alone or missing assurance cannot establish a verified UI label", () => {
  for (const checks of [
    [{ name: "consistency_check", status: "pass", assurance: "model_review" }],
    [{ name: "schema_check", status: "pass" }],
    [{ status: "pass", assurance: "deterministic" }, { status: "pass" }],
    [{ status: "pass", assurance: "deterministic" }, { status: "pass", assurance: "trusted_by_model" }],
  ]) assert.equal(reportVerificationLabel("verified", checks), "Unverified");
});

test("verification display reads WP6 names and assurance without exposing internal evidence", () => {
  assert.deepEqual(verificationCheckDetails({
    name: "consistency_check", verifier: "legacy_name", status: "pass", assurance: "model_review",
    summary: "The reviewer listed no unsupported claims.", evidence: { provider_state: { encrypted_content: "opaque" } },
  }, 0), {
    name: "consistency check", status: "pass", assurance: "Model review", detail: "The reviewer listed no unsupported claims.",
  });
  assert.deepEqual(verificationCheckDetails({ verifier: "schema_check", result: "pass", assurance: "deterministic", reason: "Schema matched." }, 0), {
    name: "schema check", status: "pass", assurance: "Deterministic check", detail: "Schema matched.",
  });
  assert.deepEqual(verificationCheckDetails({ status: "verified", evidence: "untrusted data" }, 2), {
    name: "Check 3", status: "inconclusive", assurance: "Assurance not recorded", detail: "",
  });
});
