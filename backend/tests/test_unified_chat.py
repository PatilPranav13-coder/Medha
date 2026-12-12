from dataclasses import replace

from fastapi.testclient import TestClient
import pytest

from app.api import conversations
from app.services import ai, native_model
from .test_chat_safety import completed


def test_one_public_model_and_real_checkpoint_generation(signed_in: TestClient, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from medha_local_llm.model import MedhaTransformer, ModelConfig, save_checkpoint
    from medha_local_llm.tokenizer import ByteBPETokenizer
    from medha_local_llm.unified import EXPERTS, assemble
    import json

    torch.manual_seed(17)
    vocab = ByteBPETokenizer()
    paths = {}
    questions = ["hello sample", "linear experiment", "electronic structure"]
    for i, name in enumerate(EXPERTS):
        config = ModelConfig(vocab_size=vocab.vocab_size, block_size=320, n_embed=16 + i * 8,
                             n_heads=2, n_kv_heads=1, n_layers=1, dropout=0)
        net = MedhaTransformer(config)
        paths[name] = tmp_path / (name + ".pt")
        save_checkpoint(paths[name], net, vocab)
    training = tmp_path / "routing.jsonl"
    training.write_text("\n".join(json.dumps({"prompt": q, "expert": n}) for q, n in zip(questions, EXPERTS)))
    bundle = tmp_path / "one.pt"
    assemble(paths, training, bundle, prototype=True)
    cfg = replace(ai.settings, ai_provider="native", ai_model="Medha", ai_models=("Medha",),
                  native_checkpoint=str(bundle), native_format="unified", native_max_tokens=12)
    for module in (ai, native_model, conversations):
        monkeypatch.setattr(module, "settings", cfg)
    for key, value in (("_loaded", None), ("_identity", None), ("_metadata", {})):
        monkeypatch.setattr(native_model, key, value)
    assert [m["id"] for m in ai.model_catalog()["models"]] == ["Medha"]
    with pytest.raises(ValueError, match="one public model"):
        replace(cfg, ai_models=("Medha", "other"))
    # Random fixture decoders may emit arbitrary bytes. Replace only token
    # sampling, keeping routing, tokenizer, load and signed-in persistence real.
    selected = []
    expected = "    return 2\n"
    def deterministic(self, ids, **_kwargs):
        selected.append(self.config.n_embed)
        suffix = torch.tensor([[*vocab.encode(expected), vocab.special_token_ids["<user>"]]], device=ids.device)
        return torch.cat((ids, suffix), dim=1)
    monkeypatch.setattr(MedhaTransformer, "generate", deterministic)
    path = "/api/conversations/" + signed_in.post("/api/conversations", json={"mode": "engineering"}).json()["id"] + "/messages"
    for question in questions:
        text, event = completed(signed_in.post(path, json={"content": question}))
        assert text == expected and event["model"] == "Medha" and event["model_provider"] == "native"
    assert all(m["content"] == expected for m in signed_in.get(path).json() if m["role"] == "assistant")
    assert selected == [16, 24, 32]
    status = native_model.verify_native()
    assert status["profile"] == "local-prototype" and set(status["expert_parameters"]) == set(EXPERTS)
    assert len({m["model_version"] for m in signed_in.get(path).json() if m["role"] == "assistant"}) == 1
