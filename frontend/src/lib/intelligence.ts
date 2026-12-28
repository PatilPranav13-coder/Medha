import type { Message } from "./api";
import type { Platform } from "@/app/factory/types";

const contextLabels = {
  user: "Personal", project: "Project", episode: "Past work", technical: "Technical", code: "Source code",
};
const origins = {
  memory: "saved memory", document: "project document", lab: "Lab", factory: "App Developer",
  task: "previous task", project: "project notes", preferences: "account settings",
};

export function contextBreakdown(context: Receipt["context"]) {
  const groups = new Map<string, number>();
  let cost = 0;
  for (const item of context.items ?? []) {
    const label = contextLabels[item.kind] + " · " + origins[item.origin]
      + (item.chunk ? " · passage " + item.chunk : "")
      + (item.compressed ? " · excerpt" : "");
    groups.set(label, (groups.get(label) ?? 0) + 1);
    cost += item.cost;
  }
  const rows = Array.from(groups, ([label, count]) => count === 1 ? label : label + " × " + count);
  return { rows, cost, title: context.stage === "selected" ? "Selected context" : "Available context" };
}

export const taskApi = "/api/intelligence/tasks";
export type LabTool = "dc_resistor" | "brayton_sweep" | "decay_ode";
export type SearchMode = "off" | "auto" | "always";
export type TaskDraft = {
  prompt: string;
  project_id: string | null;
  search_mode: SearchMode;
  platforms: Platform[];
  tool_id: LabTool | null;
  inputs: Record<string, number | string>;
};
export type Receipt = Omit<TaskDraft, "prompt" | "inputs"> & {
  id: string;
  task: {
    intent: string;
    risk: string;
    complexity: string;
    requirements: string[];
    constraints: string[];
    capabilities: string[];
    acceptance_criteria: string[];
  };
  workflow: "chat" | "code" | "research" | "factory" | "engineering" | "simulation"
    | "training" | "os" | "robotics" | "aerospace";
  plan: string[];
  planning_version: string;
  status: string;
  reason: string | null;
  model_profile: string | null;
  classifier_profile?: string | null;
  provider: string | null;
  run_id: string | null;
  conversation_id: string | null;
  answer: string | null;
  context: {
    memory_ids: string[];
    document_ids: string[];
    stage?: "preview" | "selected";
    conflicts?: number;
    budget?: number;
    items?: {
      kind: "user" | "project" | "episode" | "technical" | "code";
      origin: "memory" | "document" | "lab" | "factory" | "task" | "project" | "preferences";
      record_id: string;
      chunk?: number | null;
      compressed: boolean;
      cost: number;
    }[];
  };
  verification: {
    kind: string; passed: boolean | null; message_id: string | null; source_numbers: number[];
    checks: number | null; input_hash: string | null; result_hash: string | null; run_state: string | null;
  };
  usage: {
    input_tokens: number | null; output_tokens: number | null; charged_tokens: number | null;
    estimated_cost_usd: string | null; tools: string[]; gateway_calls: number;
  };
};

// Only server-issued IDs may occupy a path segment. In particular, URL encoding
// alone would preserve "." or ".." and could target a different endpoint.
export function isRecordId(id: string | null): id is string {
  return typeof id === "string" && /^[a-z0-9_-]{1,36}$/i.test(id);
}

export function taskPath(id: string) {
  if (!isRecordId(id)) throw new Error("Invalid task link.");
  return taskApi + "/" + id;
}

type SavedTask = Pick<Receipt, "id" | "status" | "workflow">;
export type Operation = "preview" | "dispatch" | "refresh" | "cancel";

export function allowedActions(receipt: SavedTask | null, prompt: string) {
  const status = receipt?.status ?? "";
  const labRunning = status === "running" && (receipt?.workflow === "engineering" || receipt?.workflow === "simulation");
  return {
    dispatch: status === "planned" && !!prompt.trim(),
    cancel: !labRunning && ["planned", "queued", "running", "awaiting_approval"].includes(status),
  };
}

export function taskRequest(operation: Operation, draft: TaskDraft, receipt: SavedTask | null):
  { path: string; init: RequestInit } | null {
  if (operation === "preview") {
    if (receipt || !draft.prompt.trim()) return null;
    const { prompt, project_id, search_mode, platforms, tool_id, inputs } = draft;
    const body = JSON.stringify({ prompt, project_id, search_mode, platforms, tool_id, inputs });
    return { path: taskApi, init: { method: "POST", body } };
  }
  if (!receipt || !isRecordId(receipt.id)) return null;
  const path = taskPath(receipt.id);
  const allowed = allowedActions(receipt, draft.prompt);
  if (operation === "refresh") return { path, init: { method: "GET" } };
  if (operation === "dispatch" && allowed.dispatch) {
    return { path: path + "/dispatch", init: { method: "POST", body: JSON.stringify({ prompt: draft.prompt }) } };
  }
  if (operation === "cancel" && allowed.cancel) return { path: path + "/cancel", init: { method: "POST" } };
  return null;
}

export function workflowLink(receipt: Pick<Receipt, "workflow" | "conversation_id" | "project_id" | "run_id">) {
  const { workflow, conversation_id, project_id, run_id } = receipt;
  if (["chat", "code", "research"].includes(workflow) && isRecordId(conversation_id)) {
    return { name: "Conversation", href: "/?conversation=" + conversation_id };
  }
  if (!isRecordId(project_id) || !isRecordId(run_id)) return null;
  const query = new URLSearchParams({ project: project_id, run: run_id });
  if (workflow === "factory" && run_id !== "new" && run_id !== "catalog") {
    return { name: "App Developer", href: "/factory?" + query };
  }
  if (workflow === "engineering" || workflow === "simulation") {
    return { name: "Computational Lab", href: "/lab?" + query };
  }
  return null;
}

// Mirror the server's intent check even when the fact itself may be rejected.
export function isMemoryCommand(content: string): boolean {
  return /^\s*(?:please[,\s]+)?remember\b/i.test(content);
}

export function chatSharing(content: string, search: SearchMode, contribute: boolean) {
  return isMemoryCommand(content)
    ? { search_mode: "off", contribute_to_pool: false }
    : { search_mode: search, contribute_to_pool: contribute };
}

// Older conversations can have a title copied from the first message.
export function conversationTitle(title: string): string {
  return isMemoryCommand(title) ? "Private conversation" : title;
}

// A routed conversation can carry a gateway-only model name. Follow-up
// messages use the workspace catalogue and its own model allowlist.
export function conversationModel(requested: string, models: ReadonlyArray<{ id: string }>): string {
  return models.some(model => model.id === requested) ? requested : models[0]?.id ?? "";
}

// A stale or foreign link must never open another project's latest approval.
export function linkedRecord<T extends { id: string }>(items: T[], requested: string | null): T | null {
  return requested === null ? items[0] ?? null : items.find(item => item.id === requested) ?? null;
}

export function verificationSummary(evidence: Receipt["verification"]) {
  if (evidence.kind === "citations") {
    return evidence.passed === true ? "Citations matched saved sources. Claims still need review." : "No verified citations";
  }
  if (evidence.passed === false) return "Checks failed";
  if (evidence.passed === true) return "Recorded checks passed";
  if (evidence.kind === "message") return "Message saved · Answer unverified";
  if (evidence.kind === "safety") return "Local safety response";
  return "No verification result";
}

export type FileReceipt = {
  message_id: string;
  source_number: number;
  document_id: string;
  filename: string;
  page: number | null;
  chunk: number;
  sha256: string;
};

export type ConversationContext = {
  enabled: boolean;
  summary: { turns: number; lines: string[]; updated_at: string } | null;
  attachments: FileReceipt[];
};

export function conversationContextRequest(id: string, enabled?: boolean) {
  if (!isRecordId(id)) throw new Error("Invalid conversation.");
  const path = "/api/conversations/" + id + "/context";
  if (enabled === undefined) return { path, init: { method: "GET" } };
  // The server derives both excerpts and file references from this chat.
  if (typeof enabled !== "boolean") throw new Error("Invalid summary setting.");
  return { path, init: { method: "PATCH", body: JSON.stringify({ enabled }) } };
}

export function documentPassageLink(project: string | null, file: FileReceipt): string | null {
  const page = file.page ?? 1;
  if (!isRecordId(project) || !isRecordId(file.document_id)
    || !Number.isSafeInteger(page) || page < 1
    || !Number.isSafeInteger(file.chunk) || file.chunk < 1) return null;
  // Build a local reader link without trusting a filename or a supplied URL.
  return "/papers/reader?" + new URLSearchParams({
    project, document: file.document_id, chunk: String(file.chunk), page: String(page),
  });
}

export function fileCitationLink(file: FileReceipt): string | null {
  if (!isRecordId(file.message_id) || !Number.isSafeInteger(file.source_number) || file.source_number < 1) return null;
  return "#source-" + file.message_id + "-" + file.source_number;
}

type ContextMessage = Pick<Message, "role" | "model_provider" | "content" | "summary_used" | "memory_count">;

export function promptContextLabel(message: ContextMessage, streaming: boolean): string {
  const { role, content, model_provider, summary_used, memory_count = 0 } = message;
  if (streaming || role !== "assistant" || !content || !model_provider
    || ["extractive", "safety", "memory", "calculator", "catalogue"].includes(model_provider)) return "";
  const items = [];
  if (summary_used === true) items.push("an earlier chat summary");
  if (Number.isSafeInteger(memory_count) && memory_count > 0 && memory_count <= 6) {
    items.push(memory_count === 1 ? "1 saved memory" : memory_count + " saved memories");
  }
  return items.length ? "Prompt included " + items.join(" and ") + "." : "";
}

// Only rebrand our own legacy provider labels. Keep other model IDs, saved
// provenance and message text unchanged.
export function displayModelName(name: string, provider?: string): string {
  if (provider === "native" && ["medha-native", "Medha", "Nivo"].includes(name)) return "Nivaru";
  if (provider === "memory" && ["Medha Memory", "Nivo Memory"].includes(name)) return "Nivaru Memory";
  if (provider === "safety" && ["Medha safety", "Nivo safety"].includes(name)) return "Nivaru safety";
  return name;
}
