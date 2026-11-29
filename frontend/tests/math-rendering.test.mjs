import assert from "node:assert/strict";
import { createRequire } from "node:module";
import test from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkMath from "remark-math";

const require = createRequire(import.meta.url);

test("the chat Markdown pipeline renders inline and block mathematics", () => {
  const html = renderToStaticMarkup(createElement(ReactMarkdown, {
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex],
  }, "Inline $x^2$ and a block:\n\n$$\n\\frac{1}{2}\n$$"));
  assert.match(html, /class="katex"/);
  assert.match(html, /class="katex-display"/);
  assert.match(html, /<math /);
  assert.doesNotMatch(html, /katex-error/);
});

// Check each consumer so a vulnerable transitive renderer cannot remain behind
// after updating only the application's direct dependency (GHSA-238p-pmpm-9mq7).
for (const consumer of ["katex", "rehype-katex", "micromark-extension-math"]) {
  test(`${consumer} ignores inherited permission to load external resources`, () => {
    const consumerRequire = createRequire(require.resolve(consumer));
    const katex = consumerRequire("katex");
    const options = Object.create({ trust: true });
    const html = katex.renderToString(
      String.raw`\includegraphics{https://example.invalid/tracking.png}`,
      options,
    );
    assert.doesNotMatch(html, /<img\b|\bsrc=["']https:\/\/example\.invalid/i);
  });
}
