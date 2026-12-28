import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const read = path => readFileSync(new URL(path, import.meta.url), "utf8");

test("the workspace title, wordmark, package and selectors use Nivaru", () => {
  const packageJson = JSON.parse(read("../package.json"));
  const lock = JSON.parse(read("../package-lock.json"));
  assert.equal(packageJson.name, "nivaru-workspace");
  assert.equal(lock.name, packageJson.name);
  assert.equal(lock.packages[""].name, packageJson.name);
  assert.match(read("../src/app/layout.tsx"), /title: "Nivaru/);
  assert.match(read("../src/components/workspace-ui.tsx"), /className="nivaru-brand"/);
  assert.match(read("../src/components/workspace-ui.tsx"), /<span>Nivaru<\/span>/);
  for (const path of ["signin.css", "responsive.css", "chat-files.css"]) {
    assert.match(read("../src/app/" + path), /\.nivaru-brand\b/);
    assert.doesNotMatch(read("../src/app/" + path), /\.medha-brand\b/);
  }
  assert.match(read("../src/app/chat-tools.css"), /::highlight\(nivaru-match\)/);
  assert.match(read("../src/components/chat-actions.tsx"), /CSS\.highlights\.set\("nivaru-match"/);
  assert.match(read("../src/components/chat-actions.tsx"), /CSS\.highlights\?\.delete\("nivaru-match"/);
});

test("the UI rebrand preserves the established theme storage key", () => {
  assert.match(read("../src/components/workspace.tsx"), /getItem\("medha-theme"\)/);
  assert.match(read("../src/components/workspace.tsx"), /setItem\("medha-theme", theme\)/);
});

test("INT-02 workspace instructions and streaming messages use the current name", () => {
  for (const path of ["app/intelligence/receipt.tsx", "components/conversation-context.tsx",
    "components/workspace.tsx", "lib/api.ts"]) {
    assert.doesNotMatch(read("../src/" + path), /\bNivo\b/);
  }
});
