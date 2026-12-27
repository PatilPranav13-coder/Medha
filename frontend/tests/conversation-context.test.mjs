import assert from "node:assert/strict";
import test from "node:test";
import { conversationContextRequest, documentPassageLink, fileCitationLink, promptContextLabel } from "../src/lib/intelligence.ts";

const conversation = "8ef84aa2-f47e-45cf-8b76-5288313cbce3";
const path = "/api/conversations/" + conversation + "/context";
const citation = {
  message_id: "message1", document_id: "doc1", source_number: 3, page: 12, chunk: 7,
  filename: "research.pdf", sha256: "a".repeat(64),
};

test("opening a conversation summary is read-only and disabling sends only the explicit setting", () => {
  assert.deepEqual(conversationContextRequest(conversation), { path, init: { method: "GET" } });
  for (const enabled of [true, false]) {
    assert.deepEqual(conversationContextRequest(conversation, enabled), {
      path, init: { method: "PATCH", body: JSON.stringify({ enabled }) },
    });
  }
  for (const bad of ["false", null, 1, { enabled: true, summary: "private" }]) {
    assert.throws(() => conversationContextRequest(conversation, bad));
  }
});

test("file references point to the saved reply and exact passage without copying filenames or hashes into links", () => {
  const file = { ...citation, filename: 'evil.pdf?project=other#<img>', url: "https://elsewhere.example" };
  assert.equal(documentPassageLink("owner", file), "/papers/reader?project=owner&document=doc1&chunk=7&page=12");
  assert.equal(documentPassageLink("owner", { ...file, page: null }), "/papers/reader?project=owner&document=doc1&chunk=7&page=1");
  assert.equal(fileCitationLink(file), "#source-message1-3");
  assert.equal(fileCitationLink({ ...file, message_id: "message2" }), "#source-message2-3");
});

test("invalid identifiers cannot change the target chat or generate links", () => {
  for (const id of [null, "", ".", "..", "../current", "%2f", "doc?x=1", "doc#x", "x".repeat(37)]) {
    assert.throws(() => conversationContextRequest(id, false));
    assert.equal(documentPassageLink(id, citation), null);
    assert.equal(documentPassageLink("owner", { ...citation, document_id: id }), null);
    assert.equal(fileCitationLink({ ...citation, message_id: id }), null);
  }
});

test("passage, page and source positions must be positive whole numbers", () => {
  for (const value of [0, -1, 2.5, "1", "1&x", Infinity, Number.MAX_SAFE_INTEGER + 1]) {
    assert.equal(documentPassageLink("owner", { ...citation, chunk: value }), null);
    assert.equal(documentPassageLink("owner", { ...citation, page: value }), null);
    assert.equal(fileCitationLink({ ...citation, source_number: value }), null);
  }
});

test("only measured context in a completed model reply gets a prompt label", () => {
  const reply = { role: "assistant", content: "A completed reply", model_provider: "native" };
  assert.equal(promptContextLabel(reply, false), "");
  assert.equal(promptContextLabel({ ...reply, summary_used: false, memory_count: 0 }, false), "");
  assert.equal(promptContextLabel({ ...reply, summary_used: true }, false), "Prompt included an earlier chat summary.");
  assert.equal(promptContextLabel({ ...reply, memory_count: 1 }, false), "Prompt included 1 saved memory.");
  assert.equal(promptContextLabel({ ...reply, summary_used: true, memory_count: 6 }, false),
    "Prompt included an earlier chat summary and 6 saved memories.");
  for (const count of [-1, 3.4, 7, "2", NaN]) {
    assert.equal(promptContextLabel({ ...reply, summary_used: "yes", memory_count: count }, false), "");
  }
});

test("partial output, local actions and extraction never claim prompt use", () => {
  const reply = { role: "assistant", content: "Answer", model_provider: "ollama", summary_used: true, memory_count: 2 };
  assert.equal(promptContextLabel(reply, true), "");
  for (const role of ["user", "system"]) assert.equal(promptContextLabel({ ...reply, role }, false), "");
  assert.equal(promptContextLabel({ ...reply, content: "" }, false), "");
  for (const model_provider of ["", "memory", "safety", "extractive", "catalogue", "calculator"]) {
    assert.equal(promptContextLabel({ ...reply, model_provider }, false), "");
  }
});
