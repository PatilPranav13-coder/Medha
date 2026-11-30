import type { AgentBounds, AgentRun } from "./agent";
import type { DocumentFile } from "./api";

export type ReproductionMethod = "csv_summary" | "linear_regression";
export type ReproductionConfig = {
  methods: { id: ReproductionMethod; name: string; metrics: string[] }[];
  limits: { csv_bytes: number }; required_tools: string[]; sandbox_enabled: boolean;
};
export type ReproductionProfile = {
  id: string; model: string; tier: string; enabled?: boolean; supports_tools?: boolean; credential_configured?: boolean;
  max_output_tokens?: number;
};
export type DocumentDetail = {
  document: { id: string; filename: string; extension: string; sha256: string };
  columns: string[]; passages: { id: string; page: number | null; content: string }[]; has_more: boolean;
};
export type ReproductionSpec = {
  schema_version: number; method: ReproductionMethod; columns: { column?: string; x_column?: string; y_column?: string };
  input_units: { column?: string; x_column?: string; y_column?: string };
  paper: { document_id: string; filename: string; sha256: string; passage_id: string; page: number | null; quote: string };
  dataset: { document_id: string; filename: string; sha256: string; text_sha256: string };
  target: { metric: string; value: number; absolute_tolerance: number }; binding_sha256: string;
};
export type ReproductionResult = {
  metrics: Record<string, number | null>; units: Record<string, string>;
  series: Record<string, number>[];
  comparison: { status: "matched" | "different"; metric: string; observed: number; target: number; absolute_tolerance: number; difference: number };
  assumptions: string[]; unresolved: string[]; verification?: unknown; series_truncated?: boolean;
  axis_labels?: { x: string; y: string };
};
export type Reproduction = {
  run: AgentRun; spec: ReproductionSpec; result: ReproductionResult | null; studio_app_id: string | null;
  downloads: { report: string; bundle: string }; publication_error?: string;
};
export type ReproductionDraft = {
  projectId: string; paperId: string; datasetId: string; passageId: string; quote: string; goal: string;
  method: ReproductionMethod; column: string; xColumn: string; yColumn: string;
  columnUnit: string; xUnit: string; yUnit: string; metric: string; target: string; tolerance: string;
  profileId: string; maxTokens: string; maxCost: string; maxSeconds: string;
};
export type ReproductionPayload = {
  project_id: string; paper_document_id: string; dataset_document_id: string; passage_id: string;
  quote: string; goal: string; method: ReproductionMethod; profile_id: string;
  column?: string; x_column?: string; y_column?: string;
  input_units: Record<string, string>; target: { metric: string; value: number; absolute_tolerance: number };
  bounds: AgentBounds;
};

export const reproductionPath = (id: string) => `/api/reproductions/${encodeURIComponent(id)}`;
export const documentDetailPath = (projectId: string, documentId: string, offset = 0) => {
  if (!Number.isSafeInteger(offset) || offset < 0) throw new Error("Invalid passage offset.");
  return `/api/reproductions/projects/${encodeURIComponent(projectId)}/documents/${encodeURIComponent(documentId)}?offset=${offset}`;
};
export const paperExtensions = ["pdf", "txt", "md"];
export const reproductionOutputTokens = 4096;
export const isCsvDocument = (document: Pick<DocumentFile, "extension">) => document.extension.replace(/^\./, "").toLowerCase() === "csv";
export const isPaperDocument = (document: Pick<DocumentFile, "extension">) => paperExtensions.includes(document.extension.replace(/^\./, "").toLowerCase());
export const availableProfiles = (profiles: ReproductionProfile[]) => profiles.filter((profile) =>
  profile.enabled !== false && profile.supports_tools !== false && profile.credential_configured !== false &&
  typeof profile.max_output_tokens === "number" && Number.isSafeInteger(profile.max_output_tokens) &&
  profile.max_output_tokens >= reproductionOutputTokens);

function required(value: string, label: string, max = 12000): string {
  if (typeof value !== "string" || !value.trim() || value.length > max || value.includes("\0")) {
    throw new Error(`Enter a valid ${label}.`);
  }
  return value.trim();
}

function finite(value: string, label: string, minimum = -Number.MAX_VALUE, maximum = Number.MAX_VALUE): number {
  if (typeof value !== "string" || !value.trim()) throw new Error(`Enter ${label}.`);
  const parsed = Number(value);
  if (!Number.isFinite(parsed) || parsed < minimum || parsed > maximum) throw new Error(`Enter a valid ${label}.`);
  return parsed;
}

export function validateSourceUpload(file: { name: string; size: number }, kind: "paper" | "dataset", csvBytes: number): void {
  const extension = file.name.split(".").at(-1)?.toLowerCase();
  if (!Number.isSafeInteger(file.size) || file.size <= 0) throw new Error("Choose a nonempty source file.");
  if (kind === "dataset") {
    if (extension !== "csv") throw new Error("Choose a CSV dataset.");
    if (file.size > csvBytes) throw new Error(`The dataset must be no larger than ${csvBytes.toLocaleString()} bytes.`);
  } else if (!extension || !paperExtensions.includes(extension)) {
    throw new Error("Choose a digital PDF, TXT, or Markdown paper.");
  }
}

/** Build only approved fields; the server still checks ownership, snapshots and permissions. */
export function buildReproductionPayload(draft: ReproductionDraft, context: {
  config: ReproductionConfig; profiles: ReproductionProfile[]; paper: DocumentDetail | null;
  dataset: DocumentDetail | null; datasetFile: DocumentFile | undefined;
}): ReproductionPayload {
  const { config, profiles, paper, dataset, datasetFile } = context;
  if (!config.sandbox_enabled) throw new Error("The isolated execution worker must be enabled before starting.");
  const profileId = required(draft.profileId, "model profile", 80);
  if (!availableProfiles(profiles).some((profile) => profile.id === profileId)) {
    throw new Error("Choose an available model profile from your account.");
  }
  const method = config.methods.find((item) => item.id === draft.method);
  if (!method || !["csv_summary", "linear_regression"].includes(method.id)) throw new Error("Choose a supported analysis method.");
  if (!paper || paper.document.id !== draft.paperId || !isPaperDocument(paper.document)) throw new Error("Choose a paper from this project.");
  if (!dataset || dataset.document.id !== draft.datasetId || !datasetFile || datasetFile.id !== draft.datasetId || !isCsvDocument(datasetFile)) {
    throw new Error("Choose a CSV dataset from this project.");
  }
  validateSourceUpload({ name: datasetFile.filename, size: datasetFile.size_bytes }, "dataset", config.limits.csv_bytes);
  if (draft.paperId === draft.datasetId) throw new Error("The paper and dataset must be separate sources.");
  const passage = paper.passages.find((item) => item.id === draft.passageId);
  const quote = required(draft.quote, "verbatim quotation", 2000);
  if (!passage || !passage.content.includes(quote)) throw new Error("The quotation must appear verbatim in the selected passage.");
  if (!method.metrics.includes(draft.metric)) throw new Error("Choose a metric supported by the selected method.");
  const maxTokens = finite(draft.maxTokens, "token budget", 1, 1_000_000);
  const maxSeconds = finite(draft.maxSeconds, "time limit", 1, 86_400);
  if (!Number.isSafeInteger(maxTokens) || !Number.isSafeInteger(maxSeconds)) throw new Error("Token and time limits must be whole numbers.");
  finite(draft.maxCost, "cost budget", 0, 1000);
  const goal = required(draft.goal, "reproduction goal", 3000);
  if (goal.length < 10) throw new Error("Describe the reproduction goal in at least 10 characters.");
  const payload: ReproductionPayload = {
    project_id: required(draft.projectId, "project", 36), paper_document_id: draft.paperId,
    dataset_document_id: draft.datasetId, passage_id: passage.id, quote,
    goal, method: method.id, profile_id: profileId,
    input_units: {}, target: { metric: draft.metric, value: finite(draft.target, "reported target", -1e18, 1e18),
      absolute_tolerance: finite(draft.tolerance, "absolute tolerance", 0, 1e12) },
    bounds: { max_steps: 160, max_seconds: maxSeconds, max_tokens: maxTokens, max_cost_usd: draft.maxCost.trim(),
      max_output_tokens: reproductionOutputTokens, max_tool_calls_per_tool: 24, max_repairs: 2 },
  };
  const column = (value: string) => {
    if (!value || value.length > 80 || !dataset.columns.includes(value)) throw new Error("Choose columns present in the selected dataset.");
    return value;
  };
  const unit = (value: string, label: string) => {
    const clean = required(value, label, 64);
    if ([...clean].some((character) => character.charCodeAt(0) < 32)) throw new Error(`Enter a valid ${label}.`);
    return clean;
  };
  if (method.id === "csv_summary") {
    payload.column = column(draft.column);
    payload.input_units = { column: unit(draft.columnUnit, "measurement unit") };
  } else {
    payload.x_column = column(draft.xColumn); payload.y_column = column(draft.yColumn);
    if (payload.x_column === payload.y_column) throw new Error("Choose different predictor and response columns.");
    payload.input_units = { x_column: unit(draft.xUnit, "predictor unit"), y_column: unit(draft.yUnit, "response unit") };
  }
  return payload;
}

const terminalStates = new Set(["succeeded", "failed", "cancelled", "budget_exhausted"]);
export const canDownloadReproduction = (run: AgentRun) => terminalStates.has(run.state);

/** Presentation gate only. Publication rechecks canonical proof records on the server. */
export function canPublishReproduction(value: Pick<Reproduction, "run" | "studio_app_id">): boolean {
  const { run } = value;
  const summary = run.final_report?.verification;
  if (value.studio_app_id || run.state !== "succeeded" || summary?.status !== "verified" || !run.acceptance_criteria.length ||
      summary.checks.length !== run.acceptance_criteria.length) return false;
  const seen = new Set<number>();
  let deterministic = false;
  for (const raw of summary.checks) {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) return false;
    const check = raw as Record<string, unknown>;
    const index = check.criterion_index;
    if (typeof index !== "number" || !Number.isSafeInteger(index) || index < 0 || index >= run.acceptance_criteria.length || seen.has(index) ||
        run.acceptance_criteria[index]?.verifier !== check.name || check.status !== "pass" ||
        !["deterministic", "model_review"].includes(String(check.assurance))) return false;
    deterministic ||= check.assurance === "deterministic";
    seen.add(index);
  }
  return deterministic;
}

export function reproductionDownload(value: Reproduction, kind: "report" | "bundle"): string | null {
  if (!canDownloadReproduction(value.run)) return null;
  if (kind === "bundle" && (!value.studio_app_id || !value.result || value.publication_error ||
      !canPublishReproduction({ ...value, studio_app_id: null }))) return null;
  const expected = `${reproductionPath(value.run.id)}/${kind === "report" ? "report" : "export"}`;
  // Do not turn an unexpected remote URL or script into an authenticated link.
  return value.downloads[kind] === expected ? expected : null;
}

export function plotData(method: ReproductionMethod, series: Record<string, number>[]) {
  if (method !== "csv_summary" && method !== "linear_regression") return null;
  const keys = method === "linear_regression" ? ["x", "y", "fitted"] : ["observation", "value"];
  if (!Array.isArray(series) || series.length > 10000 || series.some((row) => !row || keys.some((key) =>
    typeof row[key] !== "number" || !Number.isFinite(row[key])))) return null;
  const rows = series.slice(0, 200);
  if (!rows.length) return null;
  const xs = rows.map((row) => row[keys[0]]);
  const ys = rows.flatMap((row) => keys.slice(1).map((key) => row[key]));
  // Scaling before subtracting avoids Infinity from two finite large values.
  const xScale = Math.max(...xs.map(Math.abs), 1), yScale = Math.max(...ys.map(Math.abs), 1);
  const xMin = Math.min(...xs) / xScale, xMax = Math.max(...xs) / xScale;
  const yMin = Math.min(...ys) / yScale, yMax = Math.max(...ys) / yScale;
  const x = (value: number) => 64 + 552 * (value / xScale - xMin) / (xMax - xMin || 1);
  const y = (value: number) => 220 - 184 * (value / yScale - yMin) / (yMax - yMin || 1);
  return {
    keys, rows, omitted: series.length - rows.length,
    points: rows.map((row) => ({ x: x(row[keys[0]]), y: y(row[keys[1]]) })),
    fitted: method === "linear_regression" ? [...rows].sort((a, b) => a.x - b.x).map((row) => ({ x: x(row.x), y: y(row.fitted) })) : [],
    xMin: Math.min(...xs), xMax: Math.max(...xs), yMin: Math.min(...ys), yMax: Math.max(...ys),
  };
}

export function studioExecutionLabel(record: { revision: number; sha256: string; execution_status?: string; test_evidence?: unknown }): string {
  if (record.execution_status !== "tests_passed" || record.revision !== 1 || !/^[a-f0-9]{64}$/.test(record.sha256) || !record.test_evidence ||
      typeof record.test_evidence !== "object" || Array.isArray(record.test_evidence)) return "Execution not recorded for this revision";
  const proof = record.test_evidence as Record<string, unknown>;
  return proof.revision === record.revision && proof.source_sha256 === record.sha256
    ? "Tests passed for this revision" : "Execution not recorded for this revision";
}
