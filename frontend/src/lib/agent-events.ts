/** Pure parsers shared by the run console and offline Node contract tests. */
export const agentEventTypes = [
  "step_started", "step_finished", "text_delta", "tool_call", "approval_required",
  "verification", "budget", "done", "error",
] as const;

export type AgentEventType = typeof agentEventTypes[number];
export type AgentEvent = { id: number; type: AgentEventType; data: Record<string, unknown> };
export type AcceptanceCriterion = { description: string; verifier: string; arguments: Record<string, unknown> };
const verifiers = new Set(["tests_pass", "numeric_check", "citation_check", "schema_check", "consistency_check", "code_review_check"]);
const eventTypes = new Set<string>(agentEventTypes);

export function parseAcceptanceCriteria(text: string, allowEmpty = true): AcceptanceCriterion[] {
  let value: unknown;
  try { value = JSON.parse(text); } catch { throw new Error("Acceptance criteria must be valid JSON."); }
  if (!Array.isArray(value) || (!allowEmpty && value.length === 0) || value.length > 20) {
    throw new Error(allowEmpty ? "Use a JSON array with up to 20 acceptance criteria." : "Include at least one acceptance criterion, up to 20.");
  }
  return value.map((item: unknown) => {
    if (typeof item !== "object" || item === null || Array.isArray(item)) throw new Error("Each criterion must be an object.");
    const criterion = item as Record<string, unknown>;
    if (Object.keys(criterion).some((key) => !["description", "verifier", "arguments"].includes(key)) ||
        typeof criterion.description !== "string" || !criterion.description.trim() || criterion.description.length > 2000 ||
        typeof criterion.verifier !== "string" || !verifiers.has(criterion.verifier) ||
        typeof criterion.arguments !== "object" || criterion.arguments === null || Array.isArray(criterion.arguments)) {
      throw new Error("Each criterion needs description, a supported verifier, and an arguments object.");
    }
    if (new TextEncoder().encode(JSON.stringify(criterion.arguments)).length > 16384) throw new Error("Each criterion's arguments must fit within 16 KiB.");
    return { description: criterion.description, verifier: criterion.verifier, arguments: criterion.arguments as Record<string, unknown> };
  });
}

/** Reproduction source bindings and mandatory checks cannot be edited in either console. */
export function canEditApprovalCriteria(saved: unknown, proposed: unknown, requested = true): boolean {
  const protectedCriteria = [saved, proposed].some((criteria) => Array.isArray(criteria) && criteria.some((criterion) =>
    criterion !== null && typeof criterion === "object" && !Array.isArray(criterion) && criterion.verifier === "reproduction_check"));
  return requested && !protectedCriteria;
}

/** Undefined keeps protected approval requests limited to the exact approval hash. */
export function parseEditableApprovalCriteria(text: string, saved: unknown, proposed: unknown, requested = true): AcceptanceCriterion[] | undefined {
  return canEditApprovalCriteria(saved, proposed, requested) ? parseAcceptanceCriteria(text, false) : undefined;
}

export function createAgentEventParser(onEvent: (event: AgentEvent) => void, after = 0, maxFrameChars = 131072) {
  if (!Number.isSafeInteger(after) || after < 0) throw new Error("Invalid event cursor.");
  let buffer = "";
  let cursor = after;

  function consume(frame: string) {
    if (frame.length > maxFrameChars) throw new Error("The event stream exceeded its size limit.");
    let type = "message";
    let id = "";
    const lines: string[] = [];
    for (const line of frame.split(/\r?\n/)) {
      if (line.startsWith(":")) continue;
      const colon = line.indexOf(":");
      const field = colon < 0 ? line : line.slice(0, colon);
      const value = colon < 0 ? "" : line.slice(colon + 1).replace(/^ /, "");
      if (field === "event") type = value;
      else if (field === "id") id = value;
      else if (field === "data") lines.push(value);
    }
    if (!lines.length) return;
    if (!eventTypes.has(type)) return; // Forward-compatible heartbeat/extension events.
    const transportError = type === "error" && id === "";
    if (!transportError && (!/^\d+$/.test(id) || !Number.isSafeInteger(Number(id)))) throw new Error("The event stream supplied an invalid event ID.");
    const sequence = transportError ? cursor : Number(id);
    if (!transportError && sequence <= cursor) return; // Reconnects can replay already observed events.
    let data: unknown;
    try { data = JSON.parse(lines.join("\n")); } catch { throw new Error("The event stream supplied invalid JSON."); }
    if (typeof data !== "object" || data === null || Array.isArray(data)) throw new Error("The event stream supplied an invalid payload.");
    cursor = sequence;
    onEvent({ id: sequence, type: type as AgentEventType, data: data as Record<string, unknown> });
  }

  return {
    push(chunk: string) {
      buffer += chunk;
      let separator: RegExpExecArray | null;
      while ((separator = /\r?\n\r?\n/.exec(buffer)) !== null) {
        consume(buffer.slice(0, separator.index));
        buffer = buffer.slice(separator.index + separator[0].length);
      }
      if (buffer.length > maxFrameChars) throw new Error("The event stream exceeded its size limit.");
    },
    finish() {
      if (buffer.trim()) throw new Error("The event stream ended before the last event was complete.");
      return cursor;
    },
    get cursor() { return cursor; },
  };
}

/** Never turn an absent or failed check set into a verified label. */
export function reportVerificationLabel(status: string | undefined, checks: unknown[]): string {
  if (status === "failed") return "Checks failed";
  let deterministic = false;
  const passed = checks.length > 0 && checks.every((check) => {
    if (typeof check !== "object" || check === null) return false;
    const record = check as Record<string, unknown>;
    if (record.assurance === "deterministic") deterministic = true;
    return (record.status ?? record.result) === "pass" && ["deterministic", "model_review"].includes(String(record.assurance));
  });
  return status === "verified" && passed && deterministic ? "Passed the listed checks" : "Unverified";
}

/** Present the public check contract without rendering arbitrary evidence payloads. */
export function verificationCheckDetails(check: unknown, index: number) {
  const record = typeof check === "object" && check !== null ? check as Record<string, unknown> : {};
  const name = typeof record.name === "string" && record.name.trim() ? record.name :
    typeof record.verifier === "string" && record.verifier.trim() ? record.verifier : `Check ${index + 1}`;
  const outcome = record.status ?? record.result;
  return {
    name: name.replaceAll("_", " "),
    status: typeof outcome === "string" && ["pass", "fail", "inconclusive"].includes(outcome) ? outcome : "inconclusive",
    detail: typeof record.summary === "string" ? record.summary : typeof record.reason === "string" ? record.reason : "",
    assurance: record.assurance === "model_review" ? "Model review" : record.assurance === "deterministic" ? "Deterministic check" : "Assurance not recorded",
  };
}

/** An approval must not hide internal provider state inside its displayed action. */
export function approvalActionPreview(action: Record<string, unknown>): string | null {
  function hasInternal(value: unknown): boolean {
    if (Array.isArray(value)) return value.some(hasInternal);
    if (typeof value !== "object" || value === null) return false;
    return Object.entries(value).some(([key, item]) => ["provider_state", "encrypted_content"].includes(key) || hasInternal(item));
  }
  return hasInternal(action) ? null : JSON.stringify(action, null, 2);
}
