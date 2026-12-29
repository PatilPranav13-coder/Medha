import type { Provider, Publication } from "./source-provenance";

export type Mode = "code" | "research" | "architecture" | "engineering";
export type BuildTarget = "auto" | "apple" | "android" | "windows" | "cross_platform";

export interface User {
  id: string;
  email: string;
  display_name: string;
  share_new_messages: boolean;
  plan: string;
  created_at: string;
}

export interface Project {
  id: string;
  name: string;
  description: string;
  instructions: string;
  created_at: string;
  updated_at: string;
}

export interface Conversation {
  id: string;
  project_id: string | null;
  title: string;
  mode: Mode;
  model_name: string;
  created_at: string;
  updated_at: string;
}

export interface Source extends Publication {
  passage_sha256?: string;
  evidence_spans?: {
    field: "snippet" | "title";
    kind: "title" | "excerpt" | "measurement";
    start: number;
    end: number;
    citation: number;
    sha256: string;
  }[];
  n?: number;
  provider?: Provider;
  reader_path?: string;
  title: string;
  url: string;
  snippet?: string;
  kind?: string;
  attribution?: string;
  authors?: string;
  year?: string;
  venue?: string;
}

export interface Message {
  summary_used?: boolean;
  memory_count?: number;
  model_provider?: string;
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  model_name: string;
  input_tokens: number | null;
  output_tokens: number | null;
  sources: Source[];
  created_at: string;
}

export interface DocumentFile {
  id: string;
  filename: string;
  extension: string;
  size_bytes: number;
  created_at: string;
  chunk_count: number;
  sha256?: string | null;
  source_url?: string;
  license_label?: string;
  original_available?: boolean;
  training_allowed?: boolean;
}

export interface Memory {
  kind: "preference" | "semantic" | "project_fact" | "decision" | "episodic" | "technical";
  importance: number;
  valid_until: string | null;
  id: string;
  project_id: string | null;
  label: string;
  content: string;
  created_at: string;
}

export interface ModelCatalog {
  provider: string;
  configured: boolean;
  models: { id: string; name: string }[];
  gateway?: { enabled: boolean; frontier_enabled: boolean; profiles: { id: string; model: string; tier: string }[] };
  native?: { status: string; configured: boolean; checkpoint_present: boolean; runtime_available: boolean; capability_evaluated: boolean; notice: string; checkpoint_sha256?: string; parameters?: number; context_tokens?: number; device?: string; format?: "unified"; profile?: "local-prototype" | "100m-1b-1t"; expert_parameters?: Record<string, number>; planner_parameters?: number };
}

const API_BASE = (process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000").replace(/\/$/, "");

export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (init.body && !(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers,
    credentials: "include",
    cache: "no-store",
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new ApiError(data.detail || `Request failed (${response.status})`, response.status);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export async function streamPost(
  path: string,
  body: unknown,
  handlers: { onDelta: (text: string) => void; onDone: (data: Record<string, unknown>) => void; onError: (message: string) => void },
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    credentials: "include",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new ApiError(data.detail || `Request failed (${response.status})`, response.status);
  }
  if (!response.body) throw new Error("The server did not open a response stream.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let terminal = false;
  const consume = (frame: string) => {
    if (terminal) return;
    const data = frame
      .split(/\r?\n/)
      .filter((item) => item.startsWith("data:"))
      .map((item) => item.slice(5).trimStart())
      .join("\n");
    if (!data) return;
    try {
      const event = JSON.parse(data) as Record<string, unknown>;
      if (typeof event.error === "string") {
        terminal = true;
        handlers.onError(event.error);
        return;
      }
      if (typeof event.delta === "string") handlers.onDelta(event.delta);
      if (event.done === true) {
        terminal = true;
        handlers.onDone(event);
      }
    } catch {
      terminal = true;
      handlers.onError("Nivaru received an invalid stream event.");
    }
  };
  try {
    while (true) {
      const { done, value } = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
      const frames = buffer.split(/\r?\n\r?\n/);
      buffer = frames.pop() || "";
      frames.forEach(consume);
      if (terminal) {
        // Some proxies hold the stream open after the durable completion event.
        if (!done) void reader.cancel().catch(() => {});
        return;
      }
      if (done) break;
    }
    if (buffer.trim()) consume(buffer);
    if (!terminal) {
      throw new Error("The response stream ended before Nivaru confirmed completion. Reopen the conversation to check saved messages.");
    }
  } finally {
    reader.releaseLock();
  }
}

export const apiBase = API_BASE;
