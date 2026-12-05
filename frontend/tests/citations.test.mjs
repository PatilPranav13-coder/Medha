import assert from "node:assert/strict";
import test from "node:test";
import { citationParts, remarkCitations } from "../src/lib/citation-links.mjs";

test("a displayed citation points to that message's persisted source number", () => {
  const parts = citationParts("Values [2] and [9].", "turn-7", [{ n: 2 }]);
  assert.equal(parts.map(part => part.value).join(""), "Values [2] and [9].");
  assert.deepEqual(parts.filter(part => part.href), [{ value: "[2]", href: "#source-turn-7-2" }]);
  assert.equal(citationParts("[2]", "legacy", [{}])[0].href, undefined);
});

test("preserve code, existing links and private file text when linking model citations", () => {
  const tree = { type: "root", children: [{ type: "paragraph", children: [
    { type: "text", value: "Measured [1]" }, { type: "inlineCode", value: "a[1]" },
    { type: "link", url: "https://example.org", children: [{ type: "text", value: "[1]" }] },
  ] }] };
  remarkCitations({ messageId: "turn", sources: [{ n: 1 }] })(tree);
  const children = tree.children[0].children;
  assert.equal(children[1].url, "#source-turn-1");
  assert.equal(children[2].value, "a[1]");
  assert.equal(children[3].children[0].type, "text");
});
