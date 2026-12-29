from dataclasses import replace

import pytest
from . import signup_details


def test_logout_revokes_copied_cookie(signed_in):
    token = signed_in.cookies.get("medha_session")
    assert signed_in.get("/api/auth/me").status_code == 200
    signed_in.post("/api/auth/logout")
    assert signed_in.get("/api/auth/me", headers={"Cookie": f"medha_session={token}"}).status_code == 401


def test_oversize_and_cross_site_requests_are_rejected(signed_in):
    assert signed_in.post("/api/projects", content="x" * 256001).status_code == 413
    assert signed_in.post("/api/projects", json={"name": "Private"},
                          headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403


def test_registration_can_be_closed(client, monkeypatch):
    from app.api import auth
    monkeypatch.setattr(auth, "settings", replace(auth.settings, registration_enabled=False))
    assert client.post("/api/auth/register", json=signup_details("new@example.org", "secret-password-long")).status_code == 403


def test_activity_is_private_and_contains_no_content(signed_in):
    response = signed_in.post("/api/projects", json={"name": "Highly private research 3491", "instructions": "A secret input"})
    assert response.status_code == 201
    assert response.headers["x-request-id"]
    log = signed_in.get("/api/activity")
    assert log.status_code == 200
    assert any(item["action"] == "POST /api/projects" for item in log.json())
    assert "Highly private" not in log.text
    assert "secret input" not in log.text
    signed_in.post("/api/auth/logout")
    signed_in.post("/api/auth/register", json=signup_details("other@lab.example", "another-test-password"))
    assert signed_in.get("/api/activity").json() == []


def test_capabilities_report_limits_and_native_missing_checkpoint(signed_in, monkeypatch, tmp_path):
    from app.services import ai, native_model
    config = replace(ai.settings, ai_provider="native", native_checkpoint=str(tmp_path / "absent.pt"))
    monkeypatch.setattr(ai, "settings", config)
    monkeypatch.setattr(native_model, "settings", config)
    result = signed_in.get("/api/capabilities").json()
    assert result["model"]["configured"] is False
    assert result["model"]["native"]["status"] == "checkpoint_missing"
    with pytest.raises(ai.AIConfigurationError):
        ai.require_model()
    assert any(row["status"] == "architecture_specification" for row in result["capabilities"])


def test_model_output_has_latency_and_provider(signed_in, monkeypatch):
    from app.api import conversations

    async def fake_stream(*args, on_usage=None):
        if on_usage:
            on_usage(3, 4)
        yield "Test answer"

    monkeypatch.setattr(conversations, "stream_chat", fake_stream)
    chat = signed_in.post("/api/conversations", json={"title": "Provenance"}).json()
    response = signed_in.post(f"/api/conversations/{chat['id']}/messages", json={"content": "Test", "web_search": False})
    assert '"done": true' in response.text
    message = signed_in.get(f"/api/conversations/{chat['id']}/messages").json()[-1]
    assert message["model_provider"] == "ollama"
    assert message["latency_ms"] >= 0
    assert message["model_version"] == "test-model"


@pytest.mark.parametrize("tokenizer_version", [1, 2, 3])
def test_native_inference_and_corrupt_checkpoint(tmp_path, monkeypatch, client, tokenizer_version):
    pytest.importorskip("torch")
    from app import main
    from app.services import ai, native_model
    from fastapi.testclient import TestClient
    from medha_local_llm.model import MedhaTransformer, ModelConfig, save_checkpoint
    from medha_local_llm.tokenizer import ByteBPETokenizer

    tokenizer = (ByteBPETokenizer(version=1) if tokenizer_version == 1 else
                 ByteBPETokenizer.train("Hello Nivaru " * 5, vocab_size=284, version=tokenizer_version))
    model = MedhaTransformer(ModelConfig(vocab_size=tokenizer.vocab_size, block_size=32,
                                        n_embed=32, n_heads=4, n_layers=1, dropout=0.0))
    checkpoint = tmp_path / "tiny.pt"
    save_checkpoint(checkpoint, model, tokenizer)
    config = replace(native_model.settings, ai_provider="native", require_chat=True,
                     native_checkpoint=str(checkpoint), native_device="cpu", native_max_tokens=4)
    for module in (main, ai, native_model):
        monkeypatch.setattr(module, "settings", config)
    monkeypatch.setattr(native_model, "_loaded", None)
    monkeypatch.setattr(native_model, "_identity", None)
    with TestClient(main.app) as running:
        probe = running.get("/readyz")
        assert probe.status_code == 200 and probe.json() == {"status": "ready", "database": "ready", "chat": "loaded"}
    status = native_model.native_status()
    assert status["status"] == "loaded" and status["capability_evaluated"] is False
    assert len(status["checkpoint_sha256"]) == 64
    from app.services.model_context import PromptTooLong, fit_prompt
    budget = native_model.native_prompt_budget()
    prepared, _ = fit_prompt(budget, "M", "Hello", [], [])
    exact = len(tokenizer.encode_chat(prepared, add_assistant_prompt=True))
    assert budget.window == 32 and budget.output == 4
    assert exact == budget.template + sum(budget.cost(m["content"]) for m in prepared)
    assert native_model.generate_native(prepared, max_tokens=1)[2] == 1
    with pytest.raises(PromptTooLong):
        native_model.generate_native([{"role": "user", "content": "界" * 40}])
    text, inputs, outputs, version = native_model.generate_native([{"role": "user", "content": "Hello"}])
    assert isinstance(text, str) and inputs > 0 and 1 <= outputs <= 4
    assert version == status["checkpoint_sha256"]
    # Force one multibyte character across two actual sampling steps.
    # No partial character, special token or duplicated final text may escape.
    import torch
    sampled_ids = iter([*tokenizer.encode("Δx"), tokenizer.eos_token_id])
    with monkeypatch.context() as patch:
        patch.setattr(torch, "multinomial", lambda *a, **kw: torch.tensor([[next(sampled_ids)]]))
        deltas = []
        streamed = native_model.generate_native(prepared, on_delta=deltas.append)
        assert deltas == ["Δ", "x"]
        assert streamed == ("Δx", exact, 4, version)
    checkpoint.write_bytes(b"corrupt checkpoint with private data")
    with pytest.raises(ValueError, match="corrupt or incompatible"):
        with TestClient(main.app):
            pass


@pytest.mark.parametrize("disconnect_at", ["prefill", "last_token"])
def test_cpu_decoder_stops_without_a_stream_callback(monkeypatch, disconnect_at):
    """The fast path skips module hooks and a buffered answer has no token callback."""
    from threading import Event

    torch = pytest.importorskip("torch")
    if not hasattr(torch.nn.functional, "rms_norm"):
        pytest.skip("Fast CPU generation requires RMSNorm")
    from app.services import native_model
    from medha_local_llm.cpu_decode import CPUDecoder
    from medha_local_llm.model import MedhaTransformer, ModelConfig
    from medha_local_llm.tokenizer import ByteBPETokenizer

    tok = ByteBPETokenizer(version=3)
    net = MedhaTransformer(ModelConfig(vocab_size=tok.vocab_size, block_size=64, n_layers=100,
                                       n_embed=16, n_heads=2, n_kv_heads=1)).eval()
    monkeypatch.setattr(native_model, "_load", lambda: (net, tok, torch.device("cpu")))
    monkeypatch.setattr(native_model, "_metadata", {"checkpoint_sha256": "a" * 64})
    monkeypatch.setattr(native_model, "settings", replace(
        native_model.settings, native_format="decoder", native_device="cpu", native_kv_cache_dtype="none",
    ))
    stop = Event()
    decode = CPUDecoder.__call__
    sample = torch.multinomial
    calls = []

    def prefill(*args, **kwargs):
        logits = decode(*args, **kwargs)
        calls.append("prefill")
        if disconnect_at == "prefill":
            stop.set()
        return logits

    def last_token(*args, **kwargs):
        calls.append("last_token")
        stop.set()
        return sample(*args, **kwargs)

    monkeypatch.setattr(CPUDecoder, "__call__", prefill)
    monkeypatch.setattr(torch, "multinomial", last_token)
    with pytest.raises(InterruptedError, match="cancelled"):
        native_model.generate_native([{"role": "user", "content": "Hello"}], stop=stop, max_tokens=1)
    assert calls == (["prefill"] if disconnect_at == "prefill" else ["prefill", "last_token"])


def test_atomic_checkpoint_replacement_invalidates_the_cached_model(tmp_path, monkeypatch) -> None:
    import os
    from app.services import native_model

    checkpoint, rotated = tmp_path / "model.pt", tmp_path / "next.pt"
    checkpoint.write_bytes(b"old")
    previous = checkpoint.stat()
    rotated.write_bytes(b"new")
    # Deployment copies can preserve size and modification timestamps.
    os.utime(rotated, ns=(previous.st_atime_ns, previous.st_mtime_ns))
    monkeypatch.setattr(native_model, "settings", replace(native_model.settings, native_checkpoint=str(checkpoint)))
    monkeypatch.setattr(native_model, "_loaded", ())
    monkeypatch.setattr(native_model, "_identity", native_model._file_identity(checkpoint))
    monkeypatch.setattr(native_model, "_metadata", {"checkpoint_sha256": "old"})
    assert native_model.native_status()["status"] == "loaded"
    rotated.replace(checkpoint)
    status = native_model.native_status()
    assert status["status"] != "loaded" and "checkpoint_sha256" not in status


def test_checkpoint_rotation_during_load_cannot_mislabel_weights(tmp_path, monkeypatch) -> None:
    pytest.importorskip("torch")
    from app.services import native_model
    from medha_local_llm import model
    from medha_local_llm.tokenizer import ByteBPETokenizer

    tokenizer = ByteBPETokenizer()
    net = model.MedhaTransformer(model.ModelConfig(
        vocab_size=tokenizer.vocab_size, block_size=32, n_embed=32, n_heads=4, n_layers=1,
    ))
    checkpoint = tmp_path / "tiny.pt"
    model.save_checkpoint(checkpoint, net, tokenizer)
    config = replace(native_model.settings, native_format="decoder", native_checkpoint=str(checkpoint), native_device="cpu")
    monkeypatch.setattr(native_model, "settings", config)
    monkeypatch.setattr(native_model, "_loaded", None)
    monkeypatch.setattr(native_model, "_identity", None)
    monkeypatch.setattr(native_model, "_metadata", {})
    load = model.load_checkpoint

    def rotate(path, device):
        loaded = load(path, device)
        path.write_bytes(b"replacement checkpoint")
        return loaded

    monkeypatch.setattr(model, "load_checkpoint", rotate)
    with pytest.raises(ValueError, match="corrupt or incompatible"):
        native_model.verify_native()
    assert native_model._loaded is None and native_model._identity is None and not native_model._metadata


def test_embedding_batch_cannot_shift_passage_identity(monkeypatch):
    import asyncio
    from app.services import ai

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"embeddings": [[1, 2], [float("nan"), 2]]}

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, *args, **kwargs):
            return Response()

    monkeypatch.setattr(ai, "settings", replace(ai.settings, embedding_model="fixture", embedding_dimension=2))
    monkeypatch.setattr(ai.httpx, "AsyncClient", Client)
    assert asyncio.run(ai.embed_texts(["first", "second"])) == []


def test_generation_persists_its_exact_version_without_rereading_checkpoint(signed_in, monkeypatch):
    from app.api import conversations
    from app.services import native_model

    async def fake_stream(*args, on_usage=None):
        on_usage(5, 3, "a" * 64)
        yield "Answer from original checkpoint"

    monkeypatch.setattr(conversations, "stream_chat", fake_stream)
    monkeypatch.setattr(native_model, "native_status", lambda: {"checkpoint_sha256": "b" * 64})
    chat = signed_in.post("/api/conversations", json={"title": "Hash attribution"}).json()
    signed_in.post(f"/api/conversations/{chat['id']}/messages", json={"content": "Hello", "web_search": False})
    answer = signed_in.get(f"/api/conversations/{chat['id']}/messages").json()[-1]
    assert answer["model_version"] == "a" * 64


def test_edited_question_cannot_receive_a_stale_answer(signed_in, monkeypatch):
    from sqlalchemy import select
    from app.api import conversations
    from app.db import SessionLocal
    from app.models import Message

    async def delayed_stream(*args, on_usage=None):
        with SessionLocal() as db:
            question = db.scalar(select(Message).where(Message.role == "user"))
            question.content = "Edited while generating"
            db.commit()
        yield "Answer to the old question"

    monkeypatch.setattr(conversations, "stream_chat", delayed_stream)
    chat = signed_in.post("/api/conversations", json={"title": "Edit race"}).json()
    response = signed_in.post(f"/api/conversations/{chat['id']}/messages", json={"content": "Old question", "web_search": False})
    assert "stale response was not saved" in response.text
    messages = signed_in.get(f"/api/conversations/{chat['id']}/messages").json()
    assert len(messages) == 1 and messages[0]["content"] == "Edited while generating"


def test_regeneration_configuration_error_preserves_existing_answer(signed_in, monkeypatch):
    from app.api import conversations

    async def response(*args, on_usage=None):
        yield "Retain this answer"

    monkeypatch.setattr(conversations, "stream_chat", response)
    chat = signed_in.post("/api/conversations", json={"title": "Retry"}).json()
    path = f"/api/conversations/{chat['id']}/messages"
    signed_in.post(path, json={"content": "Question", "web_search": False})
    answer = signed_in.get(path).json()[-1]

    def unconfigured(*args):
        raise conversations.AIConfigurationError("Checkpoint is missing")

    monkeypatch.setattr(conversations, "require_model", unconfigured)
    assert signed_in.post(f"{path}/{answer['id']}/regenerate").status_code == 503
    assert signed_in.get(path).json()[-1]["content"] == "Retain this answer"


@pytest.mark.parametrize("provider,payload", [
    ("ollama", []),
    ("ollama", "valid JSON with the wrong shape"),
    ("ollama", {"embeddings": [None]}),
    ("openai-compatible", {"data": [None]}),
    ("openai-compatible", {"data": [{"index": "wrong", "embedding": [1, 2]}]}),
])
def test_malformed_embedding_response_falls_back_without_breaking_research(monkeypatch, provider, payload):
    import asyncio
    from app.services import ai

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return payload

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, *args, **kwargs):
            return Response()

    monkeypatch.setattr(ai, "settings", replace(ai.settings, ai_provider=provider,
        ai_base_url="http://fixture.invalid", embedding_model="fixture", embedding_dimension=2))
    monkeypatch.setattr(ai.httpx, "AsyncClient", Client)
    assert asyncio.run(ai.embed_texts(["source excerpt"])) == []
