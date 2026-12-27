"""The public probe uses configured destinations and synthetic metadata only."""
from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from app import main
from app.services import ai, native_model
from . import signup_details


def test_cancelled_native_stream_signals_the_worker(monkeypatch):
    from threading import Event

    started, stopped = Event(), Event()

    def waiting_model(messages, stop, *, max_tokens=None, on_delta=None):
        started.set()
        assert stop.wait(timeout=5)
        stopped.set()
        return "unused", 1, 1, "fixture"

    monkeypatch.setattr(ai, "settings", replace(ai.settings, ai_provider="native"))
    monkeypatch.setattr(ai, "require_model", lambda _: "native")
    monkeypatch.setattr(native_model, "generate_native", waiting_model)

    async def disconnect():
        stream = ai.stream_chat([{"role": "user", "content": "hello"}], "native")
        pending = asyncio.create_task(anext(stream))
        assert await asyncio.to_thread(started.wait, 3)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert await asyncio.to_thread(stopped.wait, 3)

    asyncio.run(disconnect())


def test_live_decoder_emits_before_completion_and_accounts_once(monkeypatch):
    from threading import Event

    release = Event()

    def controlled_model(messages, stop, *, max_tokens, on_delta):
        assert max_tokens == 3
        on_delta("first")
        assert release.wait(5), "The service buffered the first delta until completion."
        on_delta(" second")
        return "first second", 4, 3, "test-checkpoint"

    monkeypatch.setattr(ai, "settings", replace(ai.settings, ai_provider="native"))
    monkeypatch.setattr(ai, "require_model", lambda _: "native")
    monkeypatch.setattr(native_model, "generate_native", controlled_model)

    async def check():
        usage = []
        stream = ai.stream_chat([], "native", lambda *args: usage.append(args), max_tokens=3)
        try:
            assert await asyncio.wait_for(anext(stream), 3) == "first"
            assert not usage
        finally:
            release.set()
        assert [text async for text in stream] == [" second"]
        assert usage == [(4, 3, "test-checkpoint")]

    asyncio.run(check())


def test_closing_after_first_delta_stops_decode_without_reporting_completion(monkeypatch):
    from threading import Event

    stopped = Event()

    def controlled_model(messages, stop, *, max_tokens, on_delta):
        on_delta("partial")
        if stop.wait(timeout=5):
            stopped.set()
        return "partial", 2, 1, "fixture"

    monkeypatch.setattr(ai, "settings", replace(ai.settings, ai_provider="native"))
    monkeypatch.setattr(ai, "require_model", lambda _: "native")
    monkeypatch.setattr(native_model, "generate_native", controlled_model)

    async def check():
        usage = []
        stream = ai.stream_chat([], "native", lambda *args: usage.append(args))
        assert await asyncio.wait_for(anext(stream), 3) == "partial"
        await stream.aclose()
        assert await asyncio.to_thread(stopped.wait, 3)
        assert not usage

    asyncio.run(check())


@pytest.mark.parametrize("interrupt", [False, True])
def test_closing_native_stream_waits_for_decode_cleanup(monkeypatch, interrupt: bool) -> None:
    from threading import Event

    finishing, release, finished = Event(), Event(), Event()

    def model(messages, stop, *, max_tokens, on_delta):
        on_delta("partial")
        assert stop.wait(5)
        finishing.set()
        assert release.wait(5)
        finished.set()
        return "partial", 2, 1, "fixture"

    monkeypatch.setattr(ai, "settings", replace(ai.settings, ai_provider="native"))
    monkeypatch.setattr(ai, "require_model", lambda _: "native")
    monkeypatch.setattr(native_model, "generate_native", model)

    async def check() -> None:
        usage = []
        stream = ai.stream_chat([], "native", lambda *args: usage.append(args))
        assert await asyncio.wait_for(anext(stream), 3) == "partial"
        closing = asyncio.create_task(stream.aclose())
        try:
            assert await asyncio.to_thread(finishing.wait, 3)
            # TurnStream releases the generation slot immediately after aclose.
            # A decoder still using that slot must first finish its cleanup.
            assert not closing.done()
            if interrupt:
                closing.cancel()
                await asyncio.sleep(0)
                assert not closing.done()
        finally:
            release.set()
        if interrupt:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(closing, 3)
        else:
            await asyncio.wait_for(closing, 3)
        assert finished.is_set() and not usage

    asyncio.run(check())


def test_native_research_draft_stays_private_until_verified(signed_in: TestClient, monkeypatch) -> None:
    from app.api import conversations
    from app.services.model_context import PromptBudget
    from .test_grounded_chat import PASSAGE, offline, research

    offline(monkeypatch)
    config = replace(ai.settings, ai_provider="native", research_synthesis=True)
    monkeypatch.setattr(ai, "settings", config)
    monkeypatch.setattr(conversations, "settings", config)
    monkeypatch.setattr(native_model, "native_status", lambda: {"configured": True})
    monkeypatch.setattr(native_model, "native_prompt_budget", lambda: PromptBudget(8192, 512))
    emitted = []

    def model(messages, stop, *, max_tokens, on_delta):
        assert PASSAGE in messages[-1]["content"]
        for fragment in ("The capacitor retained ", "480 joules at the measured voltage. ", "[1]"):
            on_delta(fragment)
            emitted.append(fragment)
        return "".join(emitted), 100, 12, "fixture"

    monkeypatch.setattr(native_model, "generate_native", model)
    project = signed_in.post("/api/projects", json={"name": "Circuit tests"}).raise_for_status().json()["id"]
    signed_in.post(f"/api/projects/{project}/documents", files={"file": ("lab.txt", PASSAGE.encode())}).raise_for_status()
    path = research(signed_in, project)
    response = signed_in.post(path, json={
        "content": "What energy did the capacitor retain?", "search_mode": "off",
    }).raise_for_status()
    assert len(emitted) == 3  # Exercise the actual native queue, even when the draft is rejected.
    events = [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")]
    saved = signed_in.get(path).raise_for_status().json()[-1]
    assert "480 joules" not in response.text
    assert [e["delta"] for e in events if "delta" in e] == [PASSAGE + " [1]"]
    assert events[-1]["done"] and events[-1]["sources"] == saved["sources"]
    assert saved["content"] == PASSAGE + " [1]" and saved["model_provider"] == "extractive"
    source, = saved["sources"]
    span, = source["evidence_spans"]
    assert source[span["field"]][span["start"]:span["end"]] == PASSAGE


def test_streamed_text_matches_full_utf8_decode_even_at_split_boundaries():
    for raw in (b"", b"   ", "  Δx = 2 μm\n  🧪  ".encode(), b"a\xff\x80 b\xf0\x9f"):
        pieces = []
        decoder = native_model._TextStream(pieces.append)
        for value in raw:
            decoder.feed(bytes([value]))
        decoder.feed(b"", final=True)
        assert "".join(pieces) == raw.decode("utf-8", errors="replace").strip()


def test_checked_native_replies_and_interrupted_streams_have_distinct_outcomes(monkeypatch):
    monkeypatch.setattr(ai, "settings", replace(ai.settings, ai_provider="native"))
    monkeypatch.setattr(ai, "require_model", lambda _: "native")

    def checked(messages, stop, *, max_tokens, on_delta):
        return "checked", 9, 1, "unified"

    def interrupted(messages, stop, *, max_tokens, on_delta):
        on_delta("partial")
        raise ValueError("decode interrupted")

    async def check():
        monkeypatch.setattr(native_model, "generate_native", checked)
        assert [text async for text in ai.stream_chat([], "native")] == ["checked"]
        monkeypatch.setattr(native_model, "generate_native", interrupted)
        stream = ai.stream_chat([], "native")
        assert await anext(stream) == "partial"
        with pytest.raises(ai.AIProviderError, match="decode interrupted"):
            await anext(stream)

    asyncio.run(check())


def test_native_decode_stops_before_the_next_step(monkeypatch):
    from threading import Event

    torch = pytest.importorskip("torch")
    stop = Event()

    class TwoStepModel(torch.nn.Module):
        config = SimpleNamespace(block_size=32)
        calls = 0

        def forward(self, tokens):
            self.calls += 1
            stop.set()  # A disconnect arrives during the first forward pass.
            return tokens

        def generate(self, tokens, **kwargs):
            return self(self(tokens))

    model = TwoStepModel()
    tokenizer = SimpleNamespace(encode_chat=lambda *a, **kw: [1], eos_token_id=2)
    monkeypatch.setattr(native_model, "_load", lambda: (model, tokenizer, torch.device("cpu")))
    with pytest.raises(InterruptedError):
        native_model.generate_native([{"role": "user", "content": "hello"}], stop)
    assert model.calls == 1
    model(torch.tensor([1]))
    assert model.calls == 2  # Cancellation must not leave a hook on the shared model.


def mock_provider(monkeypatch, handler) -> None:
    constructor = httpx.AsyncClient
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(ai.httpx, "AsyncClient", lambda **kwargs: constructor(transport=transport, **kwargs))


@pytest.mark.parametrize(("provider", "base", "body", "key", "path"), [
    ("ollama", "http://models.test/api/chat", {"models": [{"name": "lab/model:latest"}]}, "", "/api/tags"),
    ("openai-compatible", "http://models.test/v1", {"data": [{"id": "lab/model"}]}, "", "/v1/models"),
    ("openai-compatible", "http://models.test/prefix/v1/chat/completions",
     {"data": [{"id": "lab/model"}]}, "private-test-value", "/prefix/v1/models"),
])
def test_default_registered_model_is_ready(client, monkeypatch, provider, base, body, key, path):
    monkeypatch.setattr(ai, "settings", replace(ai.settings, ai_provider=provider, ai_base_url=base,
                        ai_models=("lab/model", "another"), ai_api_key=key))
    requests = []

    def registry(request):
        requests.append(request)
        assert request.method == "GET" and request.url.path == path and request.url.host == "models.test"
        assert request.headers.get("authorization") == (f"Bearer {key}" if key else None)
        assert not request.content
        return httpx.Response(200, json=body)

    mock_provider(monkeypatch, registry)
    assert ai.model_catalog()["configured"] and ai.require_model() == "lab/model"
    result = client.get("/readyz", params={"url": "https://untrusted.test", "model": "another"})
    assert result.status_code == 200 and result.headers["cache-control"] == "no-store"
    assert result.json() == {"status": "ready", "chat": "registered", "database": "ready"}
    assert client.get("/readyz").json() == result.json() and len(requests) == 1


@pytest.mark.parametrize(("status", "body", "expected"), [
    (200, b'{"data":[{"id":"other"}]}', "model_missing"),
    (200, b'{"data":[{"id":"test-model:latest"}]}', "model_missing"),
    (200, b'{"unexpected":[]}', "provider_unavailable"), (200, b"invalid", "provider_unavailable"),
    (200, b'{"data":[{"id":"test-model"}]}' + b' ' * 262144, "provider_unavailable"),
    (401, b"upstream-private-error", "provider_unavailable"), (503, b"", "provider_unavailable"),
    (307, b"", "provider_unavailable"),
], ids=["other-model", "exact-compatible-id", "wrong-schema", "invalid-json", "oversize",
        "unauthorized", "upstream-down", "redirect"])
def test_gateway_failure_keeps_workspace_available(client, monkeypatch, status, body, expected):
    monkeypatch.setattr(ai, "settings", replace(ai.settings, ai_provider="openai-compatible",
                        ai_models=("test-model",), ai_api_key="private-test-value"))
    calls = []

    def registry(request):
        calls.append(request.url.host)
        return httpx.Response(status, content=body, headers={"Location": "https://other.test"})

    mock_provider(monkeypatch, registry)
    result = client.get("/readyz")
    assert result.status_code == 503 and result.json() == {"status": "unavailable", "chat": expected, "database": "ready"}
    assert calls == ["ollama.invalid"]
    assert client.get("/health/ready").json() == {"status": "ready"} and client.get("/healthz").is_success


def test_unconfigured_or_failed_database_skips_provider(client, monkeypatch):
    mock_provider(monkeypatch, lambda _: pytest.fail("An unavailable dependency must not trigger HTTP."))
    monkeypatch.setattr(ai, "settings", replace(ai.settings, ai_model="", ai_models=()))
    result = client.get("/readyz")
    assert result.status_code == 503 and result.json()["chat"] == "unconfigured"
    main.app.dependency_overrides[main.database_ready] = lambda: False
    try:
        result = client.get("/readyz")
        assert result.status_code == 503 and result.json()["chat"] == "unchecked"
        assert client.get("/health/ready").status_code == 503
    finally:
        main.app.dependency_overrides.pop(main.database_ready)


def test_probe_deadline_and_recovery_under_concurrent_requests(monkeypatch):
    clock = [100.0]
    calls = []
    monkeypatch.setattr(ai, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(ai, "_REGISTRY_TIMEOUT", 0.05)

    async def registry(request):
        calls.append(request.url)
        if len(calls) == 1:
            await asyncio.sleep(5)
        return httpx.Response(200, json={"models": [{"model": "test-model:latest"}]})

    mock_provider(monkeypatch, registry)

    async def check():
        readiness = ai.ChatReadiness()
        first = await asyncio.wait_for(asyncio.gather(*(readiness.check() for _ in range(12))), timeout=2)
        assert first == ["provider_unavailable"] * 12 and len(calls) == 1
        clock[0] += 6
        assert await readiness.check() == "registered" and len(calls) == 2

    asyncio.run(check())


def test_public_native_probe_does_not_load_checkpoint(client, monkeypatch, tmp_path):
    checkpoint = tmp_path / "example.pt"
    checkpoint.write_bytes(b"unverified")
    settings = replace(ai.settings, ai_provider="native", native_checkpoint=str(checkpoint))
    monkeypatch.setattr(ai, "settings", settings)
    monkeypatch.setattr(native_model, "settings", settings)
    monkeypatch.setattr(native_model, "_loaded", None)
    monkeypatch.setattr(native_model, "verify_native", lambda: pytest.fail("Public probes must not load model weights."))
    result = client.get("/readyz")
    assert result.status_code == 503 and result.json()["chat"] in {"not_loaded", "runtime_missing"}
    monkeypatch.setattr(native_model, "_loaded", ())
    monkeypatch.setattr(native_model, "_identity", native_model._file_identity(checkpoint))
    checkpoint.unlink()
    assert native_model.native_status()["status"] == "checkpoint_missing"


@pytest.mark.parametrize("provider", ["ollama", "openai-compatible"])
def test_chat_required_starts_with_bounded_warmup_and_serves_a_persisted_turn(monkeypatch, client, provider):
    settings = replace(ai.settings, ai_provider=provider, require_chat=True, ai_api_key="")
    monkeypatch.setattr(ai, "settings", settings)
    monkeypatch.setattr(main, "settings", settings)
    prompts = []

    def model(request):
        if request.method == "GET":
            data = {"models": [{"name": "test-model"}]} if provider == "ollama" else {"data": [{"id": "test-model"}]}
            return httpx.Response(200, json=data)
        body = json.loads(request.content)
        prompts.append(body)
        assert "authorization" not in request.headers and body["model"] == "test-model"
        if provider == "ollama":
            return httpx.Response(200, text='{"message":{"content":"OK"},"done":true}\n')
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"OK"}}]}\n\ndata: [DONE]\n\n')

    mock_provider(monkeypatch, model)
    with TestClient(main.app) as browser:
        assert len(prompts) == 1 and prompts[0]["messages"] == [{"role": "user", "content": "Reply OK."}]
        budget = prompts[0]["options"]["num_predict"] if provider == "ollama" else prompts[0]["max_tokens"]
        assert budget == 4
        assert browser.get("/readyz").status_code == 200 and len(prompts) == 1
        assert browser.post("/api/auth/register", json=signup_details("reader@example.org", "long-test-password")).is_success
        conversation = browser.post("/api/conversations", json={"title": "Gateway check"}).json()["id"]
        path = f"/api/conversations/{conversation}/messages"
        response = browser.post(path, json={"content": "A synthetic question", "web_search": False})
        assert '"done": true' in response.text and browser.get(path).json()[-1]["content"] == "OK"
        assert len(prompts) == 2


def test_required_chat_fails_startup_with_no_model_or_empty_generation(monkeypatch):
    settings = replace(ai.settings, ai_model="", ai_models=(), require_chat=True)
    monkeypatch.setattr(main, "settings", settings)
    monkeypatch.setattr(ai, "settings", settings)
    mock_provider(monkeypatch, lambda _: httpx.Response(200, text='{"done":true}\n'))
    with pytest.raises(ai.AIConfigurationError), TestClient(main.app):
        pass
    monkeypatch.setattr(ai, "settings", replace(settings, ai_model="present"))
    with pytest.raises(ai.AIProviderError, match="no tokens"), TestClient(main.app):
        pass
