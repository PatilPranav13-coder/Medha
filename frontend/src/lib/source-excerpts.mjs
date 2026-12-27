/** API offsets index Unicode code points, while JS slice indexes UTF-16 code units. */
export function sourceExcerpts({ snippet, evidence_spans: spans }) {
  if (!snippet || !Array.isArray(spans)) return [];
  const points = Array.from(snippet);
  const selected = new Map();
  for (const span of spans) {
    if (span?.field !== "snippet") continue;
    const { start, end } = span;
    if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end > points.length || end <= start) return [];
    selected.set(start, { start, text: points.slice(start, end).join("") });
  }
  return [...selected.values()];
}
