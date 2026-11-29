import { api, apiBase, ApiError } from "./api";
import { createAgentEventParser, type AcceptanceCriterion, type AgentEvent } from "./agent-events";
import { parseToolCatalog, type ToolPermissions } from "./agent-tools";

export type AgentState = "queued" | "running" | "waiting_approval" | "paused" | "succeeded" | "failed" | "cancelled" | "budget_exhausted";
export type AgentStep = {
  id: string; sequence: number; type: string; status: string;
  input_preview: string; output_preview: string; input_hash: string; output_hash: string;
  created_at: string; completed_at: string | null;
};
export type AgentBounds = {
  max_steps: number; max_seconds: number; max_tokens: number; max_cost_usd: string | number;
  max_output_tokens: number; max_tool_calls_per_tool: number; max_repairs: number;
};
export type AgentRun = {
  id: string; goal: string; project_id: string | null; state: AgentState;
  acceptance_criteria: AcceptanceCriterion[]; bounds: AgentBounds;
  partial_report: string; final_report: null | { text: string; verification: { status: string; checks: unknown[]; limitations: string[] } };
  pending_approval: null | { kind: "plan" | "tool"; approval_hash: string; action: Record<string, unknown> };
  usage: { tokens: number; cost_usd: string | number };
  permissions?: ToolPermissions & { tainted: boolean };
  created_at: string; updated_at: string; steps?: AgentStep[];
};

export const isTerminalRun = (state: AgentState) => ["succeeded", "failed", "cancelled", "budget_exhausted"].includes(state);
export const isIdleRun = (state: AgentState) => isTerminalRun(state) || state === "paused" || state === "waiting_approval";
export const runUrl = (id: string) => `/api/agent/runs/${encodeURIComponent(id)}`;
export const getAgentRun = (id: string, signal?: AbortSignal) => api<AgentRun>(runUrl(id), { signal });
export const getAgentTools = async (signal?: AbortSignal) => parseToolCatalog(await api<unknown>("/api/agent/tools", { signal }));

export async function readAgentEvents(
  id: string,
  after: number,
  onEvent: (event: AgentEvent) => void,
  signal: AbortSignal,
): Promise<{ cursor: number; stopped: boolean }> {
  const response = await fetch(`${apiBase}${runUrl(id)}/events?after=${after}`, {
    headers: { Accept: "text/event-stream" }, credentials: "include", cache: "no-store", signal,
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new ApiError(typeof body.detail === "string" ? body.detail : `The event stream could not be opened (${response.status}).`, response.status);
  }
  if (!response.body || !response.headers.get("content-type")?.includes("text/event-stream")) throw new Error("The server did not open an event stream.");
  let stopped = false;
  const parser = createAgentEventParser((event) => {
    onEvent(event);
    if (event.type === "done") stopped = true;
  }, after);
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  try {
    while (!stopped) {
      const result = await reader.read();
      parser.push(decoder.decode(result.value, { stream: !result.done }));
      if (result.done) { parser.finish(); break; }
    }
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
  return { cursor: parser.cursor, stopped };
}

export function waitForReconnect(milliseconds: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) { reject(new DOMException("Aborted", "AbortError")); return; }
    const abort = () => { clearTimeout(timer); signal.removeEventListener("abort", abort); reject(new DOMException("Aborted", "AbortError")); };
    const timer = setTimeout(() => { signal.removeEventListener("abort", abort); resolve(); }, milliseconds);
    signal.addEventListener("abort", abort, { once: true });
  });
}
