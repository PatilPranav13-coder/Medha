"""Multilingual word selection using a learned intent and context around each span."""

from __future__ import annotations
import math
import unicodedata
import zlib
from typing import NamedTuple
import torch
from torch import Tensor, nn
from torch.nn import functional as F

try:
    from .word_pointer import WordPointer, MAX_QUERY, MAX_WORDS, words
except ImportError:
    from word_pointer import WordPointer, MAX_QUERY, MAX_WORDS, words

VERSION = 2
BUCKETS = 8192
SHAPE = 14


class Candidates(NamedTuple):
    spans: list[str]
    boundaries: list[list[int]]
    shape: list[list[float]]


def index(key: str) -> int:
    return 1 + zlib.crc32(key.encode("utf8")) % BUCKETS


def query_ids(question: str) -> list[int]:
    text = " ".join(words(unicodedata.normalize("NFC", question).casefold()))
    if not text or len(text) > MAX_QUERY:
        return []
    text = " " + text + " "
    return sorted({index(text[i : i + n]) for n in (2, 3, 4) for i in range(len(text) - n + 1)})


def candidates(message: str) -> Candidates | None:
    """Preserve literal spelling. Include short spans inside unsegmented Han text."""
    if len(message) > 256:
        return None
    parts = words(message)
    if not 0 < len(parts) <= MAX_WORDS:
        return None
    result = Candidates([], [], [])
    offset = 0
    for i, part in enumerate(parts):
        start = message.index(part, offset)
        offset = start + len(part)
        if len(part) > 40:
            continue
        bounds = [(start, offset)]
        if unicodedata.name(part[0], "").startswith("CJK") and len(part) <= 12:
            bounds.extend(
                (j, k)
                for j in range(start, offset)
                for k in range(j + 1, min(j + 4, offset) + 1)
                if (j, k) != (start, offset)
            )
        for a, b in bounds:
            if len(result.spans) >= 64:
                return None
            span = message[a:b]
            left, right = "^" + message[:a].rstrip().casefold(), message[b:].lstrip().casefold() + "$"
            result.spans.append(span)
            result.boundaries.append(
                [index("L" + left[-n:]) for n in (1, 2, 3, 4)] + [index("R" + right[:n]) for n in (1, 2, 3, 4)]
            )
            result.shape.append(
                [
                    float(i == 0 and a == start),
                    float(i + 1 == len(parts) and b == offset),
                    float(span.istitle()),
                    float(span.isupper()),
                    float(span.islower()),
                    float(span.isascii()),
                    float(i > 0 and span.istitle()),
                    min(1.0, len(span) / 8),
                    float(a == start),
                    float(b == offset),
                    float(len(span) == 1),
                    float(len(span) == 2),
                    float(len(span) == 3),
                    float(unicodedata.name(span[0], "").startswith("CJK")),
                ]
            )
    return result if result.spans else None


def pack(items: list[Candidates]) -> tuple[Tensor, Tensor]:
    width = max(len(item.spans) for item in items)
    context = [item.boundaries + [[0] * 8] * (width - len(item.spans)) for item in items]
    shape = [item.shape + [[0.0] * SHAPE] * (width - len(item.spans)) for item in items]
    return torch.tensor(context), torch.tensor(shape)


class SpanPointer(WordPointer):
    """Reuse the trusted role parser and causal mixture from the first-generation pointer."""

    def __init__(self, vocab):
        nn.Module.__init__(self)
        self.vocab = vocab
        self.grams = nn.Embedding(BUCKETS + 1, 16, padding_idx=0)
        self.intent = nn.Linear(16, 3)
        self.edges = nn.Embedding(BUCKETS + 1, 8, padding_idx=0)
        self.boundary = nn.Sequential(nn.Linear(SHAPE + 16, 32), nn.Tanh(), nn.Linear(32, 1))
        with torch.no_grad():
            for layer in (self.grams, self.edges):
                layer.weight.normal_(std=0.04)
                layer.weight[0].zero_()

    def question_scores(self, grams: Tensor) -> Tensor:
        v = F.dropout(self.grams(grams), 0.35, self.training)
        return self.intent(v.sum(1) / grams.ne(0).sum(1, keepdim=True).clamp_min(1).sqrt())

    def forward(self, context: Tensor, shape: Tensor) -> Tensor:
        edge = F.dropout(self.edges(context), 0.25, self.training)
        features = torch.cat((shape, edge[:, :, :4].mean(2), edge[:, :, 4:].mean(2)), dim=-1)
        score = self.boundary(features).squeeze(-1)
        return F.pad(score.masked_fill(context[:, :, 0] == 0, -torch.inf), (1, 0), value=0.0)

    @torch.no_grad()
    def select(self, messages: tuple[str, str, str]) -> tuple[list[int], float] | None:
        q = query_ids(messages[2])
        if not q:
            return None
        device = self.grams.weight.device
        intent = self.question_scores(torch.tensor([q], device=device))[0].softmax(0)
        turn = int(intent.argmax())
        if turn == 0:
            return None
        choices = candidates(messages[turn - 1])
        if choices is None:
            return None
        scores = self(*(x.to(device) for x in pack([choices])))[0].softmax(0)
        choice = int(scores.argmax())
        probability = float(intent[turn] * scores[choice])
        if choice == 0 or not 0.85 <= probability <= 1.0:
            return None
        ids = self.vocab.encode(choices.spans[choice - 1], allow_special_tokens=False)
        if not ids or any(i >= self.vocab.pad_token_id for i in ids):
            return None
        p = min(probability, 1.0 - 1e-6)
        return [*ids, self.vocab.eos_token_id], math.log(p / (1.0 - p))
