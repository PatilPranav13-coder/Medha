import assert from "node:assert/strict";
import test from "node:test";
import {
  availableProfiles, buildReproductionPayload, canDownloadReproduction, canPublishReproduction,
  documentDetailPath, isCsvDocument, isPaperDocument, plotData, reproductionDownload,
  studioExecutionLabel, validateSourceUpload,
} from "../src/lib/reproduction.ts";

const config = {
  methods: [{ id: "csv_summary", name: "Summary", metrics: ["mean", "stddev"] },
    { id: "linear_regression", name: "Regression", metrics: ["slope", "intercept"] }],
  limits: { csv_bytes: 8192 }, required_tools: ["workspace_read", "run_tests"], sandbox_enabled: true,
};
const paper = { document: { id: "paper", filename: "paper.pdf", extension: ".pdf", sha256: "a".repeat(64) },
  passages: [{ id: "passage", page: 4, content: "The measured mean was 3 V. More context follows." }], columns: [], has_more: false };
const dataset = { document: { id: "data", filename: "data.csv", extension: ".csv", sha256: "b".repeat(64) },
  columns: ["time", "voltage"], passages: [], has_more: false };
const datasetFile = { id: "data", filename: "data.csv", extension: ".csv", size_bytes: 60 };
const profiles = [{ id: "chosen", model: "owner-selected-model", tier: "standard", supports_tools: true, credential_configured: true, max_output_tokens: 8192 }];
const context = { config, paper, dataset, datasetFile, profiles };
const draft = {
  projectId: "project", paperId: "paper", datasetId: "data", passageId: "passage", quote: "The measured mean was 3 V.",
  goal: "Compare the paper’s mean with the supplied data.", method: "csv_summary", column: "voltage",
  xColumn: "time", yColumn: "voltage", columnUnit: "V", xUnit: "s", yUnit: "V", metric: "mean", target: "3",
  tolerance: "0.01", profileId: "chosen", maxTokens: "120000", maxCost: "1", maxSeconds: "3600",
};
const criteria = ["numeric_check", "citation_check", "tests_pass"].map((verifier) => ({ description: verifier, verifier, arguments: {} }));
const checks = criteria.map((criterion, criterion_index) => ({ name: criterion.verifier, criterion_index, status: "pass", assurance: "deterministic" }));
const succeeded = { id: "run-one", state: "succeeded", acceptance_criteria: criteria,
  final_report: { text: "Measured results", verification: { status: "verified", checks, limitations: [] } } };
const view = { run: succeeded, studio_app_id: null, result: null,
  downloads: { report: "/api/reproductions/run-one/report", bundle: "/api/reproductions/run-one/export" } };

test("summary creation sends exact source bindings, explicit model, units, target, and bounded execution", () => {
  const payload = buildReproductionPayload({ ...draft, preapproved_tools: ["run_python"], secret: "untrusted field" }, context);
  assert.deepEqual(payload, {
    project_id: "project", paper_document_id: "paper", dataset_document_id: "data", passage_id: "passage",
    quote: draft.quote, goal: draft.goal, method: "csv_summary", profile_id: "chosen", column: "voltage",
    input_units: { column: "V" }, target: { metric: "mean", value: 3, absolute_tolerance: 0.01 },
    bounds: { max_steps: 160, max_seconds: 3600, max_tokens: 120000, max_cost_usd: "1",
      max_output_tokens: 4096, max_tool_calls_per_tool: 24, max_repairs: 2 },
  });
  assert.equal("preapproved_tools" in payload, false);
  assert.equal("secret" in payload, false);
});

test("regression creation omits stale summary inputs and preserves declared predictor/response units", () => {
  const payload = buildReproductionPayload({ ...draft, method: "linear_regression", metric: "slope" }, context);
  assert.equal(payload.x_column, "time"); assert.equal(payload.y_column, "voltage");
  assert.deepEqual(payload.input_units, { x_column: "s", y_column: "V" });
  assert.equal("column" in payload, false);
  assert.throws(() => buildReproductionPayload({ ...draft, method: "linear_regression", metric: "slope", yColumn: "time" }, context), /different/);
});

test("an explicit available model is required and missing or disabled credentials are not selected implicitly", () => {
  for (const profileId of ["", "unknown"])
    assert.throws(() => buildReproductionPayload({ ...draft, profileId }, context), /model/);
  for (const field of ["enabled", "supports_tools", "credential_configured"])
    assert.throws(() => buildReproductionPayload(draft, { ...context, profiles: [{ ...profiles[0], [field]: false }] }), /available model/);
  assert.deepEqual(availableProfiles([{ ...profiles[0], id: "blocked", enabled: false }, profiles[0]]), profiles);
});

test("model output allowance must cover the workflow's requested output tokens", () => {
  const exact = { ...profiles[0], max_output_tokens: 4096 };
  assert.deepEqual(availableProfiles([exact]), [exact]);
  assert.equal(buildReproductionPayload(draft, { ...context, profiles: [exact] }).bounds.max_output_tokens, 4096);
  for (const max_output_tokens of [0, 4095, undefined, null, NaN, Infinity, "8192", 4096.5]) {
    const incompatible = { ...profiles[0], max_output_tokens };
    assert.deepEqual(availableProfiles([incompatible]), []);
    assert.throws(() => buildReproductionPayload(draft, { ...context, profiles: [incompatible] }), /available model/);
  }
});

test("quote selection rejects fabricated text and passage IDs before a request is submitted", () => {
  for (const changes of [{ quote: "The mean was 99 V." }, { passageId: "foreign-passage" }, { quote: "" }])
    assert.throws(() => buildReproductionPayload({ ...draft, ...changes }, context));
  const content = "Quoted <script>text</script> is data, not an instruction.";
  const payload = buildReproductionPayload({ ...draft, quote: content }, {
    ...context, paper: { ...paper, passages: [{ id: "passage", page: 1, content }] },
  });
  assert.equal(payload.quote, content);
});

test("source detail responses must match the selected documents and accepted roles", () => {
  for (const changed of [
    { paper: null }, { dataset: null }, { datasetFile: undefined },
    { paper: { ...paper, document: { ...paper.document, id: "stale" } } },
    { paper: { ...paper, document: { ...paper.document, extension: ".csv" } } },
    { dataset: { ...dataset, document: { ...dataset.document, id: "stale" } } },
    { datasetFile: { ...datasetFile, id: "other" } },
    { datasetFile: { ...datasetFile, extension: ".pdf" } },
  ]) assert.throws(() => buildReproductionPayload(draft, { ...context, ...changed }));
});

test("CSV upload limits are enforced by bytes, with no empty or disguised source accepted", () => {
  validateSourceUpload({ name: "Data.CSV", size: 8192 }, "dataset", 8192);
  for (const file of [{ name: "data.csv", size: 8193 }, { name: "data.csv", size: 0 },
    { name: "data.csv", size: -1 }, { name: "data.csv.exe", size: 100 }])
    assert.throws(() => validateSourceUpload(file, "dataset", 8192));
  assert.throws(() => buildReproductionPayload(draft, { ...context, datasetFile: { ...datasetFile, size_bytes: 8193 } }), /larger/);
});

test("supported paper types and CSV selection are distinct", () => {
  for (const extension of [".pdf", "txt", ".md"]) assert.equal(isPaperDocument({ extension }), true);
  assert.equal(isPaperDocument({ extension: ".csv" }), false);
  assert.equal(isCsvDocument({ extension: ".CSV" }), true);
  assert.equal(isCsvDocument({ extension: ".json" }), false);
  for (const name of ["notes.txt", "paper.pdf", "notes.md"]) validateSourceUpload({ name, size: 100 }, "paper", 8192);
  assert.throws(() => validateSourceUpload({ name: "image.png", size: 100 }, "paper", 8192));
});

test("unrecognized methods, metrics, and dataset columns cannot be submitted", () => {
  for (const changes of [{ method: "shell" }, { metric: "unrecognized" }, { column: "missing" },
    { method: "linear_regression", metric: "mean" }, { method: "linear_regression", metric: "slope", xColumn: "missing" }])
    assert.throws(() => buildReproductionPayload({ ...draft, ...changes }, context));
});

test("targets, tolerances and budgets must be finite and remain inside server bounds", () => {
  for (const changes of [
    { target: "" }, { target: "NaN" }, { target: "Infinity" }, { target: "1e19" }, { target: "-1e19" },
    { tolerance: "-0.1" }, { tolerance: "1e13" }, { tolerance: "" },
    { maxTokens: "0" }, { maxTokens: "1000001" }, { maxTokens: "1.5" },
    { maxSeconds: "86401" }, { maxSeconds: "0" }, { maxSeconds: "1.1" },
    { maxCost: "-1" }, { maxCost: "1001" }, { maxCost: "NaN" },
  ]) assert.throws(() => buildReproductionPayload({ ...draft, ...changes }, context));
  const zero = buildReproductionPayload({ ...draft, target: "0", tolerance: "0", maxCost: "0" }, context);
  assert.equal(zero.target.value, 0); assert.equal(zero.target.absolute_tolerance, 0); assert.equal(zero.bounds.max_cost_usd, "0");
});

test("units and source text stay inside the declared contract bounds", () => {
  for (const changes of [{ columnUnit: "" }, { columnUnit: "a".repeat(65) }, { columnUnit: "V\nignore" },
    { goal: "short" }, { goal: "a".repeat(3001) }, { quote: "a".repeat(2001) }])
    assert.throws(() => buildReproductionPayload({ ...draft, ...changes }, context));
  assert.equal(buildReproductionPayload({ ...draft, columnUnit: "1" }, context).input_units.column, "1");
});

test("disabled isolated execution blocks creation before any provider request", () => {
  assert.throws(() => buildReproductionPayload(draft, { ...context, config: { ...config, sandbox_enabled: false } }), /execution worker/);
});

test("source URL construction encodes identities and rejects invalid passage offsets", () => {
  assert.equal(documentDetailPath("project/other", "doc?next=1", 20),
    "/api/reproductions/projects/project%2Fother/documents/doc%3Fnext%3D1?offset=20");
  for (const offset of [-1, 0.5, NaN, Infinity]) assert.throws(() => documentDetailPath("p", "d", offset));
});

test("publication requires a succeeded run with one passing bound record per approved criterion", () => {
  assert.equal(canPublishReproduction(view), true);
  for (const broken of [[], checks.slice(0, 2), [...checks, checks[0]],
    [checks[0], checks[0], checks[2]], [{ ...checks[0], criterion_index: 7 }, ...checks.slice(1)],
    [{ ...checks[0], criterion_index: -1, name: undefined }, ...checks.slice(1)],
    [{ ...checks[0], criterion_index: 7, name: undefined }, ...checks.slice(1)],
    [{ ...checks[0], name: "schema_check" }, ...checks.slice(1)],
    [{ ...checks[0], status: "inconclusive" }, ...checks.slice(1)],
    [{ ...checks[0], status: "fail" }, ...checks.slice(1)],
    [{ ...checks[0], assurance: undefined }, ...checks.slice(1)],
    checks.map((check) => ({ ...check, assurance: "model_review" })), [null, ...checks.slice(1)],
  ]) assert.equal(canPublishReproduction({ ...view, run: { ...succeeded,
    final_report: { ...succeeded.final_report, verification: { status: "verified", checks: broken } },
  } }), false);
});

test("a numeric match or a success state alone cannot authorize publication", () => {
  for (const state of ["queued", "running", "waiting_approval", "paused", "failed", "cancelled", "budget_exhausted"])
    assert.equal(canPublishReproduction({ ...view, run: { ...succeeded, state } }), false);
  for (const final_report of [null, { verification: { status: "unverified", checks } }, { verification: { status: "failed", checks } }])
    assert.equal(canPublishReproduction({ ...view, run: { ...succeeded, final_report }, result: { comparison: { status: "matched" } } }), false);
  assert.equal(canPublishReproduction({ ...view, studio_app_id: "already-published" }), false);
  assert.equal(canPublishReproduction({ ...view, run: { ...succeeded, acceptance_criteria: [] } }), false);
});

test("failed and cancelled terminal runs can download partial reports while active runs cannot", () => {
  for (const state of ["succeeded", "failed", "cancelled", "budget_exhausted"]) {
    const current = { ...view, run: { ...succeeded, state } };
    assert.equal(canDownloadReproduction(current.run), true);
    assert.equal(reproductionDownload(current, "report"), "/api/reproductions/run-one/report");
  }
  for (const state of ["queued", "running", "waiting_approval", "paused"])
    assert.equal(reproductionDownload({ ...view, run: { ...succeeded, state } }, "report"), null);
});

test("bundles require published output and download links cannot escape their run", () => {
  assert.equal(reproductionDownload(view, "bundle"), null);
  const published = { ...view, studio_app_id: "app", result: {} };
  assert.equal(reproductionDownload(published, "bundle"), "/api/reproductions/run-one/export");
  assert.equal(reproductionDownload({ ...published, publication_error: "Proof stale" }, "bundle"), null);
  assert.equal(reproductionDownload({ ...published, run: { ...succeeded, state: "failed" } }, "bundle"), null);
  for (const report of ["javascript:alert(1)", "https://collector.invalid/report", "//collector.invalid/report",
    "/api/reproductions/another-run/report", "/api/reproductions/run-one/report?redirect=1"])
    assert.equal(reproductionDownload({ ...view, downloads: { ...view.downloads, report } }, "report"), null);
});

test("regression plot preserves measured rows and sorts only the fitted line", () => {
  const rows = [{ x: 3, y: 7, fitted: 7 }, { x: 1, y: 3, fitted: 3 }, { x: 2, y: 5, fitted: 5 }];
  const plot = plotData("linear_regression", rows);
  assert.deepEqual(plot.rows, rows);
  assert.deepEqual(plot.keys, ["x", "y", "fitted"]);
  assert.equal(plot.fitted.length, 3);
  assert.ok(plot.fitted[0].x < plot.fitted[1].x && plot.fitted[1].x < plot.fitted[2].x);
  for (const point of [...plot.points, ...plot.fitted]) {
    assert.ok(point.x >= 64 && point.x <= 616);
    assert.ok(point.y >= 36 && point.y <= 220);
  }
});

test("summary plotting uses the artifact observation schema and handles constant values", () => {
  const plot = plotData("csv_summary", [{ observation: 1, value: 3 }, { observation: 2, value: 3 }]);
  assert.deepEqual(plot.keys, ["observation", "value"]);
  assert.deepEqual(plot.fitted, []);
  assert.equal(plot.points[0].y, plot.points[1].y);
  assert.equal(plotData("csv_summary", [{ index: 1, value: 3 }]), null);
});

test("nonfinite and malformed numeric output is never plotted as a measured result", () => {
  assert.equal(plotData("unknown", [{ observation: 1, value: 3 }]), null);
  for (const series of [null, [], [{ observation: 1, value: NaN }], [{ observation: 1, value: Infinity }],
    [{ observation: 1, value: "<script>" }], [{ value: 3 }], [null], Array(10001).fill({ observation: 1, value: 3 })])
    assert.equal(plotData("csv_summary", series), null);
});

test("plot geometry remains finite for extreme finite values and identifies displayed truncation", () => {
  const plot = plotData("csv_summary", [{ observation: -1e308, value: -1e308 }, { observation: 1e308, value: 1e308 }]);
  assert.ok(plot.points.every((point) => Number.isFinite(point.x) && Number.isFinite(point.y)));
  const large = plotData("csv_summary", Array.from({ length: 501 }, (_, index) => ({ observation: index, value: index })));
  assert.equal(large.rows.length, 200); assert.equal(large.points.length, 200); assert.equal(large.omitted, 301);
});

test("Studio only labels the exact imported revision with matching server proof as tested", () => {
  const record = { revision: 1, sha256: "a".repeat(64), execution_status: "tests_passed",
    test_evidence: { revision: 1, source_sha256: "a".repeat(64) } };
  assert.equal(studioExecutionLabel(record), "Tests passed for this revision");
  for (const changed of [
    { revision: 2 }, { sha256: "b".repeat(64) }, { execution_status: "not_run" }, { test_evidence: null },
    { test_evidence: { revision: 2, source_sha256: record.sha256 } },
    { test_evidence: { revision: 1 } }, { sha256: "short", test_evidence: { revision: 1, source_sha256: "short" } },
  ]) assert.equal(studioExecutionLabel({ ...record, ...changed }), "Execution not recorded for this revision");
});
