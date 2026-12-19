export type Kind = "document" | "image";
export type PluginId = "chart" | "document" | "image" | "symbols";
export interface LibraryItem {
  id: string;
  name: string;
  created_at: string;
  record_type: "file" | "report" | "run";
  kind: Kind;
  producer: string;
  extension: string;
  size_bytes: number | null;
  original_available: boolean;
}
export interface InstalledPlugin {
  id: PluginId;
  name: string;
  enabled: boolean;
  available: boolean;
}

export const supportedFiles = ".png,.jpg,.jpeg,.gif,.webp,.doc,.docx,.pdf,.txt,.md,.py,.js,.ts,.tsx,.jsx,.html,.css,.json,.csv";
export const producerNames: Record<string, string> = {
  symbols: "Flowchart symbols", upload: "Uploaded", chart: "Chart maker", image: "Image generator", document: "Document writer",
  chat: "Chat reply", research: "Research report", lab: "Lab report",
};

export function originalPath(project: string, item: LibraryItem) {
  const path = `/api/projects/${project}`;
  if (item.record_type === "report") return `${path}/research/reports/${item.id}/export`;
  if (item.record_type === "run") return `${path}/runs/${item.id}/report`;
  return `${path}/documents/${item.id}/original`;
}
