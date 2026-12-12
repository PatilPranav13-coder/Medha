/** Pure tool catalog and permission validation shared with offline tests. */
export const toolRisks = ["read", "write", "execute", "network"] as const;
export type ToolRisk = typeof toolRisks[number];
export type AgentTool = {
  name: string;
  description: string;
  risk: ToolRisk;
  permission: string;
  available: boolean;
};
export type ToolPermissions = { tool_allowlist: string[]; preapproved_tools: string[] };
const toolName = /^[a-z][a-z0-9_]{0,63}$/;

export function parseToolCatalog(value: unknown): AgentTool[] {
  if (typeof value !== "object" || value === null || !Array.isArray((value as Record<string, unknown>).tools)) {
    throw new Error("The tool catalog could not be read. Refresh to try again.");
  }
  const names = new Set<string>();
  return ((value as Record<string, unknown>).tools as unknown[]).map((entry) => {
    if (typeof entry !== "object" || entry === null || Array.isArray(entry)) throw new Error("The tool catalog contains an unsupported entry.");
    const tool = entry as Record<string, unknown>;
    if (typeof tool.name !== "string" || !toolName.test(tool.name) || names.has(tool.name) ||
        typeof tool.description !== "string" || typeof tool.permission !== "string" || !tool.permission ||
        typeof tool.available !== "boolean" || !toolRisks.includes(tool.risk as ToolRisk)) {
      throw new Error("The tool catalog contains an unsupported entry.");
    }
    names.add(tool.name);
    return { name: tool.name, description: tool.description, risk: tool.risk as ToolRisk, permission: tool.permission, available: tool.available };
  });
}

export const supportsPreapproval = (tool: AgentTool) => tool.risk === "execute" || tool.risk === "network";

/** Empty selections grant nothing. The server independently enforces these limits. */
export function buildToolPermissions(
  selected: readonly string[], preapproved: readonly string[], catalog: readonly AgentTool[],
): ToolPermissions {
  const available = new Map(parseToolCatalog({ tools: catalog }).map((tool) => [tool.name, tool]));
  if (![selected, preapproved].every((names) => Array.isArray(names) && names.length <= 64 && names.every((name) => typeof name === "string" && toolName.test(name)))) {
    throw new Error("Choose up to 64 supported tools for this run.");
  }
  const allowlist = [...new Set(selected)].sort();
  const approvals = [...new Set(preapproved)].sort();
  if (allowlist.some((name) => !available.get(name)?.available)) throw new Error("A selected tool is unavailable. Review the tool selection before creating this run.");
  if (approvals.some((name) => !allowlist.includes(name) || !supportsPreapproval(available.get(name)!))) {
    throw new Error("Preapproval is available only for selected execution and network tools.");
  }
  return { tool_allowlist: allowlist, preapproved_tools: approvals };
}

/** Removing a tool also revokes its preapproval; adding it never grants approval. */
export function selectTool(
  current: ToolPermissions, name: string, selected: boolean, catalog: readonly AgentTool[],
): ToolPermissions {
  return buildToolPermissions(
    selected ? [...current.tool_allowlist, name] : current.tool_allowlist.filter((item) => item !== name),
    selected ? current.preapproved_tools : current.preapproved_tools.filter((item) => item !== name),
    catalog,
  );
}

/** A refreshed catalog can revoke permissions, but it can never add them. */
export function retainAvailableTools(current: ToolPermissions, catalog: readonly AgentTool[]): ToolPermissions {
  const tools = new Map(parseToolCatalog({ tools: catalog }).filter((tool) => tool.available).map((tool) => [tool.name, tool]));
  const selected = current.tool_allowlist.filter((name) => tools.has(name));
  const preapproved = current.preapproved_tools.filter((name) => selected.includes(name) && supportsPreapproval(tools.get(name)!));
  return buildToolPermissions(selected, preapproved, catalog);
}
