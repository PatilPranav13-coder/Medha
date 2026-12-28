export const platforms = ["web", "android", "ios", "macos", "windows"] as const;
export type Platform = (typeof platforms)[number];
export const platformNames: Record<Platform, string> = {
  web: "Web", android: "Android", ios: "iOS", macos: "macOS", windows: "Windows",
};

export interface FactoryTask {
  id: string;
  description: string;
  role: string;
  agent_id?: string;
  model?: string;
  status: string;
  dependencies: string[];
  paths?: string[];
  acceptance?: string[] | string;
  attempts?: number;
  started_at?: string | null;
  completed_at?: string | null;
  summary?: string;
  error?: string;
  files?: string[] | Record<string, string>;
  commit?: string;
  result?: { files?: Record<string, string>; summary?: string; issues?: string[]; commit?: string };
}

export interface FactoryEvent {
  id?: string | number;
  event_type: string;
  content: string;
  from_agent?: string;
  to_agent?: string;
  task_id?: string;
  timestamp: string;
}

export interface Agent {
  id: string;
  task_id: string;
  role: string;
  model?: string;
  status: string;
  revision: number;
  tokens: number;
  started_at?: string | null;
  completed_at?: string | null;
  workspace_hash?: string;
  paths: string[];
}

export interface Workers {
  coordinator: { online: number; last_seen: string | null };
  builder: { online: number; last_seen: string | null; runtimes?: string[] };
  gpu_utilisation: number | null;
  observed_at: string;
}

export function waitingForWorker(status: string, workers?: Workers): string | null {
  if (status === "queued" && workers?.coordinator.online === 0) return "Waiting for a coordinator";
  if (status === "verifying" && workers?.builder.online === 0) return "Waiting for a build worker";
  return null;
}

export interface RunMetrics {
  active_agents?: number;
  completed_tasks?: number;
  agent_runs?: number;
  queued_tasks?: number;
  retries?: number;
  avg_execution_seconds?: number | null;
  avg_model_latency_ms?: number | null;
  tokens_used?: number;
  reserved_tokens?: number;
  unconfirmed_tokens?: number;
  gpu_utilisation?: number | null;
  builds_attempted?: number;
  builds_passed?: number;
}

export const webRuntimes = {
  auto: "Automatic",
  typescript: "TypeScript client and Python API",
  node_server: "Node.js and TypeScript server",
} as const;
export type WebRuntime = keyof typeof webRuntimes;

export function runtimeHelp(runtime: WebRuntime, workers?: Workers) {
  if (runtime === "auto") return "Nivaru will plan a Python app and can include a TypeScript client.";
  const available = workers?.builder.runtimes;
  const requirements = runtime === "node_server"
    ? "The worker compiles the server, runs the tests and checks a browser interaction in Chromium."
    : "The worker compiles the client, runs both test suites and checks the served app.";
  if (!available) return requirements;
  const ready = runtime === "node_server" ? available.includes("node_server@1")
    : available.includes("node_web@1") && available.includes("python_app@1");
  return ready ? requirements : "Planning is available. Verification needs a compatible build worker.";
}

export function webRuntime(targets: Platform[], runtime: WebRuntime) {
  return targets.includes("web") && runtime !== "auto" && Object.hasOwn(webRuntimes, runtime)
    ? { web_runtime: runtime } : {};
}

export interface Catalog {
  workers?: Workers;
  enabled: boolean;
  models: { id: string; model: string }[];
}

export interface Check {
  profile?: string;
  seconds?: number;
  error?: unknown;
  counts?: { passed?: number; total?: number };
  stage_seconds?: number;
  exit_code?: number;
  compiler?: string;
  version?: string;
  browser_version?: string;
  observed_http?: number;
  startup_ms?: number;
  resources?: unknown;
  diagnostics?: unknown;
  output_sha256?: string;
  command?: string[] | string;
  name: string;
  status: string;
  detail?: string;
}

export interface Build {
  platform: string;
  status: string;
  downloadable?: boolean;
  detail?: string;
  sha256?: string;
}

export interface RunSummary {
  id: string;
  description: string;
  status: string;
}

export interface FactoryRun extends RunSummary {
  web_runtime?: WebRuntime;
  build_history?: {attempt_id: string; revision: number; status: string; source_sha256: string; checks: Check[]; downloadable: boolean}[];
  project_id: string;
  platforms: Platform[];
  model?: string | null;
  max_parallel: number;
  token_budget: number;
  tokens_used: number;
  plan?: { prd?: unknown; features?: unknown; architecture?: unknown; stack?: unknown; questions?: unknown } | null;
  tasks: FactoryTask[];
  events: FactoryEvent[];
  files: Record<string, string>;
  agents: Agent[];
  workers?: Workers;
  metrics?: RunMetrics;
  tokens_reserved?: number;
  unconfirmed_tokens?: number;
  updated_at?: string;
  revision?: number;
  verification?: { source_sha256?: string; passed?: boolean; checks?: Check[]; builds?: Build[]; error?: string } | null;
  error?: string;
}

export interface Brief {
  web_runtime?: WebRuntime;
  description: string;
  platforms: Platform[];
  max_parallel: number;
  token_budget: number;
  model?: string;
}

export type Action = "approve" | "pause" | "resume" | "cancel" | "retry" | "revise" | "stop_task";
export interface Control {
  action: Action;
  task_id?: string;
  instruction?: string;
  platforms?: Platform[];
}

export function eligibility(runStatus: string) {
  return {
    approve: runStatus === "awaiting_approval",
    pause: ["queued", "planning", "running", "verifying"].includes(runStatus),
    resume: runStatus === "paused",
    cancel: !["cancelled", "completed"].includes(runStatus),
    retry: ["failed", "blocked"].includes(runStatus),
    revise: !["cancelled", "paused"].includes(runStatus),
  };
}

export function reportAvailable(digest?: string) {
  return !!digest && /^[a-f0-9]{64}$/i.test(digest);
}

export function checkMeasurements(check: Check) {
  return [
    check.compiler && [check.compiler, check.version].filter(Boolean).join(" "),
    check.exit_code != null && "Exit " + check.exit_code,
    check.seconds != null && check.seconds + " s",
    check.stage_seconds != null && "Stage " + check.stage_seconds + " s",
    check.counts?.total != null && check.counts.passed != null && check.counts.passed + " / " + check.counts.total + " tests passed",
    check.observed_http != null && "HTTP " + check.observed_http,
    check.startup_ms != null && "Startup in " + check.startup_ms + " ms",
    check.browser_version && "Chromium " + check.browser_version,
  ].filter(Boolean).join(" · ");
}

export function versionPath(attemptId: string, file: "source" | "report") {
  // A database ID must occupy exactly one URL segment.
  if (!attemptId || attemptId === "." || attemptId === "..") return null;
  return "/attempts/" + encodeURIComponent(attemptId) + "/" + file;
}

export function eventCursor(events: FactoryEvent[]): number {
  const id = Number(events.at(-1)?.id);
  return Number.isSafeInteger(id) && id > 0 ? id : 0;
}

export function canDownload(build: Build | undefined): boolean {
  return build?.status === "passed" && build.downloadable === true;
}

export function human(text: string) {
  return text.replaceAll("_", " ").replaceAll("-", " ");
}

export function displayTime(value?: string | null) {
  if (!value) return "";
  const date = new Date(value);
  return Number.isFinite(date.getTime()) ? date.toLocaleString(undefined, {
    month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit",
  }) : "";
}

export function elapsed(start?: string | null, end?: string | null) {
  if (!start || !end) return "";
  const seconds = Math.max(0, Math.round((Date.parse(end) - Date.parse(start)) / 1000));
  if (!Number.isFinite(seconds)) return "";
  return seconds < 60 ? `${seconds}s` : `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
}

export const lanes = ["Pending", "Running", "Completed", "Blocked", "Failed", "Cancelled"] as const;
export function laneFor(status: string): (typeof lanes)[number] {
  if (["running", "in_progress", "verifying", "planning"].includes(status)) return "Running";
  if (["passed", "completed", "succeeded"].includes(status)) return "Completed";
  if (["blocked", "waiting_for_input"].includes(status)) return "Blocked";
  if (status === "failed") return "Failed";
  if (status === "cancelled") return "Cancelled";
  return "Pending";
}

export function dependencyLayers<T extends Pick<FactoryTask, "id" | "dependencies">>(tasks: T[]): T[][] {
  const pending = new Map(tasks.map(task => [task.id, task]));
  const layers: T[][] = [];
  while (pending.size) {
    const next = [...pending.values()].filter(task => task.dependencies.every(id => !pending.has(id)));
    if (!next.length) {
      // Keep every task inspectable if an older saved plan has a cycle.
      layers.push([...pending.values()]);
      break;
    }
    layers.push(next);
    next.forEach(task => pending.delete(task.id));
  }
  return layers;
}

export function isRunId(id: string): boolean {
  // This value comes from a shareable deep link. A dot segment or the
  // catalog endpoint would return an unrelated response instead of a run.
  return id !== "catalog" && id !== "new" && /^[a-z0-9_-]{1,36}$/i.test(id);
}

export function projectPath(id: string) {
  return `/api/projects/${encodeURIComponent(id)}/factory`;
}
