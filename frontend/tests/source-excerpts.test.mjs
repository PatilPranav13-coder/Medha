import test from "node:test";
import assert from "node:assert/strict";
import { sourceExcerpts } from "../src/lib/source-excerpts.mjs";

test("quote offsets use code points and repeated citations display once", () => {
  const prefix = "🔬 Résultat. ";
  const fact = "ऊर्जा 48 J. <literal>";
  const start = Array.from(prefix).length;
  const span = { field: "snippet", start, end: start + Array.from(fact).length };
  const snippet = prefix + fact + " Additional context.";
  assert.deepEqual(sourceExcerpts({ snippet, evidence_spans: [span, span] }), [{ start, text: fact }]);
});

test("old messages and invalid bounds do not fabricate a quote", () => {
  assert.deepEqual(sourceExcerpts({ snippet: "old" }), []);
  for (const [start, end] of [[1, 9], [-1, 2], [2, 2], [0.5, 1], [1, "2"]]) {
    assert.deepEqual(sourceExcerpts({ snippet: "raw", evidence_spans: [{ field: "snippet", start, end }] }), []);
  }
  assert.deepEqual(sourceExcerpts({ snippet: "raw", evidence_spans: [{ field: "title", start: 0, end: 3 }] }), []);
});
