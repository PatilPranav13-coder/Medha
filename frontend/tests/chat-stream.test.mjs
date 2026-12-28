import assert from "node:assert/strict";
import test from "node:test";
import { streamPost } from "../src/lib/api.ts";

function responseFrom(chunks) {
  const encoder = new TextEncoder();
  const body = new ReadableStream({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
      controller.close();
    },
  });
  return new Response(body, { status: 200, headers: { "content-type": "text/event-stream" } });
}

async function withResponse(response, run) {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => response;
  try { await run(); } finally { globalThis.fetch = originalFetch; }
}

test("chat stream accepts deltas only until one explicit terminal done event", async () => {
  await withResponse(responseFrom([
    'data: {"delta":"Hello"}\n\n',
    'data: {"delta":" world"}\n\n',
    'data: {"done":true,"model":"test-model"}\n\n',
    'data: {"delta":" ignored"}\n\n',
  ]), async () => {
    let text = "";
    const completed = [];
    const errors = [];
    await streamPost("/chat", {}, {
      onDelta: (delta) => { text += delta; },
      onDone: (event) => completed.push(event),
      onError: (message) => errors.push(message),
    });
    assert.equal(text, "Hello world");
    assert.equal(completed.length, 1);
    assert.equal(completed[0].model, "test-model");
    assert.deepEqual(errors, []);
  });
});

test("chat stream rejects a cleanly closed connection without a terminal event", async () => {
  await withResponse(responseFrom(['data: {"delta":"partial"}\n\n']), async () => {
    let text = "";
    await assert.rejects(
      streamPost("/chat", {}, {
        onDelta: (delta) => { text += delta; },
        onDone: () => assert.fail("incomplete stream must not report completion"),
        onError: () => {},
      }),
      /ended before Nivaru confirmed completion/,
    );
    assert.equal(text, "partial");
  });
});

test("chat stream joins multi-line SSE data fields before parsing JSON", async () => {
  await withResponse(responseFrom(['data: {"done":\ndata: true}\n\n']), async () => {
    let done = false;
    await streamPost("/chat", {}, {
      onDelta: () => {},
      onDone: () => { done = true; },
      onError: (message) => assert.fail(message),
    });
    assert.equal(done, true);
  });
});

test("a completed reply releases a stream even when the connection stays open", { timeout: 3000 }, async () => {
  let cancelled = false;
  const response = new Response(new ReadableStream({
    start(controller) {
      const data = 'data: {"delta":"Δ"}\r\n\r\ndata: {"done":true}\r\n\r\n';
      for (const byte of new TextEncoder().encode(data)) controller.enqueue(Uint8Array.of(byte));
    },
    cancel() { cancelled = true; },
  }));
  await withResponse(response, async () => {
    const events = [];
    await streamPost("/api/chat", {}, {
      onDelta: text => events.push(text),
      onDone: () => events.push("done"),
      onError: message => events.push(message),
    });
    assert.deepEqual(events, ["Δ", "done"]);
    assert.equal(cancelled, true);
    assert.equal(response.body.locked, false);
  });
});
