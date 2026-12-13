"""Native Medha word tagger for short English web briefs. No tool or file permissions."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import io
from pathlib import Path
import pickle
import re

import torch

from .model import MedhaTransformer, ModelConfig
from .tokenizer import ByteBPETokenizer

# Each tag reuses one of the decoder's byte logits. New lexical embeddings follow the
# existing vocabulary so all original token IDs retain their meaning.
TAGS = (
    "other",
    "accounts",
    "storage",
    "search",
    "filters",
    "dashboard",
    "projects",
    "tasks",
    "editing",
    "responsive",
    "api",
)
SYMBOLS = [ord("A") + i for i in range(len(TAGS))]
FORMAT = "medha-web-tags-v1"
MAX_WORDS = 96
MAX_BYTES = 2_000_000


def words(text: str) -> list[str]:
    if not isinstance(text, str) or len(text) > 2048:
        raise ValueError("Expected a short web brief.")
    parts = re.findall(r"\w+", text.casefold())
    if not 1 <= len(parts) <= MAX_WORDS:
        raise ValueError("Web brief outside the planner's word limit.")
    return parts


def expand(model: MedhaTransformer, tokenizer: ByteBPETokenizer, lexicon: list[str]) -> MedhaTransformer:
    """Initialise each training word from the pilot's constituent BPE vectors."""
    start = tokenizer.vocab_size
    extended = MedhaTransformer(replace(model.config, vocab_size=start + len(lexicon)))
    extended.blocks.load_state_dict(model.blocks.state_dict())
    extended.norm.load_state_dict(model.norm.state_dict())
    weight = model.token_embedding.weight
    with torch.no_grad():
        table = extended.token_embedding.weight
        table[:start].copy_(weight)
        for i, word in enumerate(lexicon):
            table[start + i].copy_(weight[tokenizer.encode(word)].mean(0))
    return extended


def encode(lexicon: list[str], parts: list[str]) -> list[int]:
    # Training words have new token IDs. Zero is the unknown-word input.
    index = {w: i for i, w in enumerate(lexicon, pilot_config().vocab_size)}
    return [index.get(w, 0) for w in parts]


def scores(model: MedhaTransformer, ids: torch.Tensor) -> torch.Tensor:
    logits, _ = model(ids)
    return logits[..., SYMBOLS]


def restore_weights(model: torch.nn.Module, state: dict) -> None:
    """Validate even rarely selected rows before publishing a planner."""
    weights = state.get("model")
    if not isinstance(weights, dict):
        raise ValueError("Missing planner weights.")
    try:
        model.load_state_dict(weights, strict=True)
    except (TypeError, RuntimeError, AttributeError, KeyError) as exc:
        raise ValueError("Incompatible planner weights.") from exc
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Non-finite planner weights.")


class WebRequirements:
    def __init__(self, model: torch.nn.Module, lexicon: list[str], digest: str):
        self.model = model.eval()
        self.lexicon = lexicon
        self.digest = digest

    @classmethod
    def load(cls, path: Path, expected_sha256: str) -> WebRequirements:
        # Operator-controlled inputs only. Hash and deserialize the very same bytes.
        with path.open("rb") as stream:
            data = stream.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES or hashlib.sha256(data).hexdigest() != expected_sha256:
            raise ValueError("Planner checkpoint failed integrity verification.")
        try:
            saved = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        except (EOFError, pickle.UnpicklingError, RuntimeError, IndexError, KeyError, TypeError, ValueError):
            # The preview reports one bounded error. Never retry with unrestricted pickle.
            raise ValueError("Unreadable planner checkpoint.") from None
        from .web_context import CONTEXT_FORMAT, ContextRequirements

        if (
            not isinstance(saved, dict)
            or saved.get("format") not in (FORMAT, CONTEXT_FORMAT)
            or saved.get("tags") != TAGS
        ):
            raise ValueError("Incompatible planner checkpoint.")
        lexicon = saved.get("lexicon")
        if (
            not isinstance(lexicon, list)
            or not 1 <= len(lexicon) <= 2048
            or not all(isinstance(w, str) and 1 <= len(w) <= 128 for w in lexicon)
            or lexicon != sorted(set(lexicon))
        ):
            raise ValueError("Incompatible planner vocabulary.")
        if saved["format"] == CONTEXT_FORMAT:
            return ContextRequirements.restore(saved, expected_sha256)
        model = MedhaTransformer(replace(pilot_config(), vocab_size=pilot_config().vocab_size + len(lexicon)))
        restore_weights(model, saved)
        return cls(model, lexicon, expected_sha256)

    @torch.inference_mode()
    def predict(self, text: str, budget: int) -> tuple[list[str], int]:
        ids = encode(self.lexicon, words(text))
        cost = len(ids)
        if cost > budget:
            raise ValueError("Planner input exceeds its token reservation.")
        logits = scores(self.model, torch.tensor([ids]))[0]
        if not torch.isfinite(logits).all():
            raise ValueError("Invalid planner output.")
        confidence, predicted = logits.softmax(-1).max(-1)
        tags = set(predicted[(confidence >= 0.8) & torch.tensor(ids).ne(0)].tolist())
        return [tag for i, tag in enumerate(TAGS) if i and i in tags], cost


def pilot_config() -> ModelConfig:
    return ModelConfig(vocab_size=320, block_size=96, n_embed=48, n_heads=4, n_kv_heads=2, n_layers=2, dropout=0.0)
