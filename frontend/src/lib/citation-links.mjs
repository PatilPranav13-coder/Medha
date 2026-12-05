/** A citation belongs to one message. Preserve literal brackets inside code and existing links. */
export function citationParts(text, messageId, sources) {
  const available = new Set(sources.map(source => source.n));
  return text.split(/(\[[1-9]\d{0,3}\])/g).filter(Boolean).map(value => {
    const number = Number(value.slice(1, -1));
    return /^\[[1-9]\d{0,3}\]$/.test(value) && available.has(number)
      ? { value, href: `#source-${messageId}-${number}` } : { value };
  });
}

export function remarkCitations({ messageId, sources }) {
  function visit(node) {
    if (!node.children || node.type === "link" || node.type === "linkReference") return;
    node.children = node.children.flatMap(child => {
      if (child.type !== "text") {
        visit(child);
        return [child];
      }
      return citationParts(child.value, messageId, sources).map(({ value, href }) => href
        ? { type: "link", url: href, children: [{ type: "text", value }] }
        : { type: "text", value });
    });
  }
  return visit;
}
