import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import test from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkMath from "remark-math";

const require = createRequire(import.meta.url);

// A nested copy can survive a top-level upgrade. Inspect the complete lockfile
// so every HTML parser used for rendered chat must carry GHSA-wp8c-jm64-5g84's fix.
test("all locked parse5 copies include the Unicode handling fix", () => {
  const lock = JSON.parse(readFileSync(new URL("../package-lock.json", import.meta.url), "utf8"));
  const parsers = Object.entries(lock.packages).filter(([path]) => /(^|\/)node_modules\/parse5$/.test(path));
  assert.ok(parsers.length > 0);
  for (const [path, { version }] of parsers) {
    assert.match(version, /^\d+\.\d+\.\d+$/);
    const [major, minor, patch] = version.split(".").map(Number);
    assert.ok(major > 8 || (major === 8 && (minor > 1 || (minor === 1 && patch >= 1))),
      `${path} resolves to ${version}`);
  }
});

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
