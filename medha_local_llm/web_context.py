"""Contextual web feature tagger. Extend the two native pilot blocks without changing chat decoding."""

from __future__ import annotations

from dataclasses import replace
from zlib import crc32

import torch
from torch import Tensor, nn

from .model import RMSNorm, TransformerBlock
from .web_requirements import SYMBOLS, TAGS, WebRequirements, pilot_config, words

CONTEXT_FORMAT = "medha-web-tags-v2"
BUCKETS = 2048
MAX_GRAMS = 24


def trigrams(word: str) -> list[str]:
    marked = "^" + word + "$"
    return [marked[i : i + 3] for i in range(min(len(word), MAX_GRAMS))]


def grams(word: str) -> list[int]:
    """Bounded, deterministic trigram IDs. Zero is reserved for padding."""
    values = [1 + crc32(t.encode("utf-8")) % BUCKETS for t in trigrams(word)]
    return values + [0] * (MAX_GRAMS - len(values))


class ContextTagger(nn.Module):
    """Two transferred causal blocks and one new contextual block with a dedicated tag head."""

    def __init__(self, vocabulary: int, bidirectional: bool = True):
        super().__init__()
        cfg = replace(pilot_config(), vocab_size=vocabulary, n_layers=3)
        self.bidirectional = bidirectional
        self.embedding = nn.Embedding(vocabulary, cfg.n_embed, padding_idx=0)
        self.subwords = nn.Sequential(
            nn.EmbeddingBag(BUCKETS + 1, 24, mode="mean", padding_idx=0),
            nn.Linear(24, cfg.n_embed, bias=False),
            nn.SiLU(),
            nn.Linear(cfg.n_embed, cfg.n_embed, bias=False),
        )
        self.blocks = nn.ModuleList(TransformerBlock(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.n_embed, cfg.rms_norm_eps)
        self.output = nn.Linear(cfg.n_embed, len(TAGS))
        # A small initial residual keeps the transferred representations usable.
        nn.init.normal_(self.blocks[-1].attention.out_proj.weight, std=0.005)
        nn.init.normal_(self.blocks[-1].feed_forward.down_proj.weight, std=0.005)

    @torch.no_grad()
    def initialize(self, parent: WebRequirements, lexicon: list[str]) -> None:
        for block, source in zip(self.blocks[:-1], parent.model.blocks, strict=True):
            block.load_state_dict(source.state_dict())
        self.norm.load_state_dict(parent.model.norm.state_dict())
        old = parent.model.token_embedding.weight
        self.output.weight.copy_(old[SYMBOLS])
        self.output.bias.zero_()
        # Embeddings are remapped by spelling because new lexemes change sort order.
        index = {word: i + pilot_config().vocab_size for i, word in enumerate(parent.lexicon)}
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.embedding.weight[0].zero_()
        for i, word in enumerate(lexicon, 1):
            if word in index:
                self.embedding.weight[i].copy_(old[index[word]])

    def forward(self, ids: Tensor, valid: Tensor, word_grams: Tensor) -> Tensor:
        # Each row of word_grams describes a distinct spelling. Unknown spellings
        # get their own character features even when there is no lexical embedding.
        vocabulary = self.embedding.num_embeddings
        features = self.subwords(word_grams)
        word_ids = ids.masked_fill(ids >= vocabulary, 0)
        if self.training:
            word_ids = word_ids.masked_fill(torch.rand(ids.shape, device=ids.device) < 0.15, 0)
        hidden = self.embedding(word_ids) + features[ids]
        for i in range(len(self.blocks) - 1):
            hidden, _ = self.blocks[i](hidden)
        hidden, _ = self.blocks[-1](hidden, encoder_mask=valid if self.bidirectional else None)
        return self.output(self.norm(hidden))


class ContextRequirements(WebRequirements):
    def __init__(self, model: ContextTagger, lexicon: list[str], digest: str):
        super().__init__(model, lexicon, digest)
        self.metadata: dict = {}
        self.lookup = {word: i for i, word in enumerate(lexicon, 1)}
        self.table = torch.tensor([grams(w) for w in ["", *lexicon]])
        self.spellings = [set(trigrams(word)) for word in lexicon]

    def spelling(self, word: str) -> list[int]:
        # Compare actual trigrams before hashing. A bucket collision with a
        # trained vector is not evidence that we have seen that spelling.
        # Require one similar training word. Independent matches scattered
        # across many unrelated words otherwise yield confident false tags.
        if not 4 <= len(word) <= MAX_GRAMS:
            return [0] * MAX_GRAMS
        parts = trigrams(word)
        unique = set(parts)
        closest = max(self.spellings, key=lambda s: len(s & unique))
        if 3 * len(closest & unique) < 2 * len(unique):
            return [0] * MAX_GRAMS
        ids = grams(word)
        for i, part in enumerate(parts):
            if part not in closest:
                ids[i] = 0
        return ids

    @classmethod
    def restore(cls, state: dict, digest: str) -> ContextRequirements:
        if type(state.get("bidirectional")) is not bool:
            raise ValueError("Invalid attention mode.")
        model = ContextTagger(len(state["lexicon"]) + 1, state["bidirectional"])
        model.load_state_dict(state["model"], strict=True)
        result = cls(model, state["lexicon"], digest)
        result.metadata = {k: v for k, v in state.items() if k not in ("model", "lexicon", "tags")}
        result.metadata["checkpoint_sha256"] = digest
        return result

    @torch.inference_mode()
    def predict(self, text: str, budget: int) -> tuple[list[str], int]:
        parts = words(text)
        if len(parts) > budget:
            raise ValueError("Planner input exceeds its token reservation.")
        # Map each unseen word to an extra row after the fixed embedding table.
        unknown = sorted(set(parts) - self.lookup.keys())
        table = self.table
        lookup = self.lookup
        if unknown:
            table = torch.cat([table, torch.tensor([self.spelling(w) for w in unknown])])
            lookup = {**lookup, **{w: len(self.table) + i for i, w in enumerate(unknown)}}
        ids = torch.tensor([[lookup[w] for w in parts]])
        logits = self.model(ids, ids.ne(0), table)[0]
        if not torch.isfinite(logits).all():
            raise ValueError("Invalid planner output.")
        confidence, predicted = logits.softmax(-1).max(-1)
        tags = set(predicted[(confidence >= 0.8) & table[ids[0]].ne(0).any(dim=1)].tolist())
        return [tag for i, tag in enumerate(TAGS) if i and i in tags], len(parts)
