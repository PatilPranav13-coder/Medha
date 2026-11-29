import { readFileSync } from "node:fs";
import { test } from "node:test";
import assert from "node:assert/strict";
const read = (path) => readFileSync(new URL(path, import.meta.url));
test("owner artwork assets have correct formats and dimensions", () => {
  const webp = read("../public/medha-logo.webp");
  assert.equal(webp.toString("ascii", 0, 4), "RIFF");
  assert.equal(webp.toString("ascii", 8, 12), "WEBP");
  const png = read("../public/medha-favicon.png");
  assert.equal(png.toString("hex", 0, 8), "89504e470d0a1a0a");
  assert.equal(png.readUInt32BE(16), 32);
  assert.equal(png.readUInt32BE(20), 32);
});
test("generation animation is response scoped and reduced-motion aware", () => {
  const workspace = read("../src/components/workspace.tsx").toString();
  const css = read("../src/app/globals.css").toString();
  assert.ok(workspace.includes("message.id === streamMessageId"));
  assert.ok(workspace.includes("setStreamMessageId(temporaryId)"));
  assert.ok(workspace.includes("<MedhaLogo generating={streaming}"));
  assert.match(css, /data-generating="true"\] img \{ animation: medha-orbit .* infinite/);
  assert.match(css, /prefers-reduced-motion: reduce\) \{ \.medha-logo\[data-generating="true"\] img \{ animation: none/);
});
