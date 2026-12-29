"""A learned, optional copy distribution over words in two earlier user turns."""
from __future__ import annotations

import math
import unicodedata
import zlib
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

BUCKETS = 4096
MAX_WORDS = 24
MAX_QUERY = 128
VERSION = 1


class Features(NamedTuple):
    query: list[int]
    words: list[str]
    shape: list[list[float]]
    turns: list[int]


def words(text: str) -> list[str]:
    """Keep original spelling. A script boundary can separate a word without spaces."""
    result: list[str] = []
    current = ""
    script = ""
    for ch in text:
        if current and unicodedata.category(ch).startswith("M"):
            current += ch
            continue
        next_script = unicodedata.name(ch, "").partition(" ")[0] if ch.isalpha() else ""
        if current and (not next_script or next_script != script):
            result.append(current)
            current = ""
        if next_script:
            current += ch
        script = next_script
    if current:
        result.append(current)
    return result


def features(previous: tuple[str, str], question: str) -> Features | None:
    """No fixed names or language-specific keywords. Encode character n-grams."""
    text = " ".join(words(unicodedata.normalize("NFC", question).casefold()))
    if not text or len(text) > MAX_QUERY:
        return None
    text = " " + text + " "
    indices = sorted({1 + zlib.crc32(text[i:i+n].encode()) % BUCKETS
                      for n in (2, 3, 4) for i in range(len(text) - n + 1)})
    candidates, shape, turns = [], [], []
    for t, message in enumerate(previous):
        parts = words(message)
        if not parts or len(parts) > MAX_WORDS:
            return None
        for i, w in enumerate(parts):
            if len(w) > 40:
                continue
            candidates.append(w)
            shape.append([float(i == 0), float(i + 1 == len(parts)), float(w.istitle()),
                          float(w.isupper()), float(w.islower()), float(w.isascii()),
                          float(i > 0 and w.istitle()), min(1., len(w)/8), i / len(parts),
                          float(len(parts) - i == 2)])
            turns.append(t)
    return Features(indices, candidates, shape, turns) if candidates else None


def batch(items: list[Features]) -> tuple[Tensor, Tensor, Tensor]:
    def pad(values: list, fill: int | list, width: int) -> list:
        return values + [fill] * (width - len(values))

    q = max(len(item.query) for item in items)
    n = max(len(item.words) for item in items)
    return (torch.tensor([pad(item.query, 0, q) for item in items]),
            torch.tensor([pad(item.shape, [0.] * 10, n) for item in items]),
            torch.tensor([pad(item.turns, -1, n) for item in items]))


class WordPointer(nn.Module):
    """Learn whether to copy, which turn to attend to, and which word within it."""
    def __init__(self, vocab):
        super().__init__()
        self.vocab = vocab
        self.embedding = nn.Embedding(BUCKETS + 1, 16, padding_idx=0)
        self.query = nn.Sequential(nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 2))
        self.salience = nn.Sequential(nn.Linear(10, 32), nn.Tanh(), nn.Linear(32, 1))
        nn.init.normal_(self.embedding.weight, std=0.06)
        with torch.no_grad():
            self.embedding.weight[0].zero_()

    def forward(self, query: Tensor, shape: Tensor, turns: Tensor) -> Tensor:
        lengths = query.ne(0).sum(1, keepdim=True).clamp_min(1)
        content = F.dropout(self.embedding(query), 0.25, self.training).sum(1) / lengths.sqrt()
        directions = self.query(content)
        score = self.salience(shape).squeeze(-1) + directions.gather(1, turns.clamp_min(0))
        # Index zero is the null action. A negative label trains abstention.
        return F.pad(score.masked_fill(turns < 0, -torch.inf), (1, 0), value=0.)

    def select(self, messages: tuple[str, str, str]) -> tuple[list[int], float] | None:
        item = features(messages[:2], messages[2])
        if item is None:
            return None
        device = self.embedding.weight.device
        scores = self(*(x.to(device) for x in batch([item])))[0]
        confidence, index = scores.softmax(0).max(0)
        # Retain the normal vocabulary distribution for uncertain decisions.
        if index.item() == 0 or not 0.97 <= confidence.item() <= 1.:
            return None
        ids = self.vocab.encode(item.words[index.item()-1], allow_special_tokens=False)
        if not ids or any(i >= self.vocab.pad_token_id for i in ids):
            return None
        p = min(confidence.item(), 1. - 1e-6)
        return [*ids, self.vocab.eos_token_id], math.log(p / (1. - p))

    def select_field(self, text: str) -> tuple[list[int], float] | None:
        return None

    def select_pair(self, first: str, second: str) -> tuple[list[int], float] | None:
        return None

    def select_history(self, messages: tuple[str, ...], history: tuple[tuple[int, ...], ...]) -> tuple[list[int], float] | None:
        return None

    def plans(self, ids: list[int]):
        """Read trusted, alternating role markers only. Never source system or tool data."""
        vocab = self.vocab
        if not ids or ids[0] != vocab.bos_token_id:
            return
        user, assistant = (vocab.special_token_ids[t] for t in ("<user>", "<assistant>"))
        expected, start = user, 0
        users: list[list[int]] = []
        past: list[tuple[int, ...]] = []
        answers_from = 0
        track = type(self).select_history is not WordPointer.select_history
        for i, token in enumerate(ids[1:], 1):
            if token < vocab.pad_token_id:
                continue
            if i == 1 and token == vocab.special_token_ids["<system>"]:
                continue
            if token != expected:
                return
            if token == user:
                if track and answers_from:
                    past.append(tuple(ids[answers_from:i]))
                start = i + 1
                expected = assistant
                continue
            users.append(ids[start:i])
            expected = user
            if track:
                answers_from = i + 1
                turns = tuple(vocab.decode(u) for u in users[-3:])
                selected = self.select_history(turns, tuple(past))
                if selected is not None:
                    yield i, selected
            elif len(users) == 1 and type(self).select_field is not WordPointer.select_field:
                selected = self.select_field(vocab.decode(users[0]))
                if selected is not None:
                    yield i, selected
            elif len(users) == 2 and type(self).select_pair is not WordPointer.select_pair:
                selected = self.select_pair(vocab.decode(users[0]), vocab.decode(users[1]))
                if selected is not None:
                    yield i, selected
            elif len(users) >= 3:
                # Restrict every prediction to its causal prefix, including when
                # teacher-forced answers and later turns are already in the tensor.
                selected = self.select(tuple(vocab.decode(turn) for turn in users[-3:]))
                if selected is not None:
                    yield i, selected

    @torch.no_grad()
    def mix(self, logits: Tensor, tokens: Tensor, offset: int, *,
            prompt_plans: list[list[tuple[int, tuple[list[int], float]]]] | None = None) -> Tensor:
        """Combine a learned point mass and LM probabilities while the prefix agrees."""
        for b, ids in enumerate(tokens.tolist()):
            actions = self.plans(ids) if prompt_plans is None else prompt_plans[b]
            for marker, (reply, log_odds) in actions:
                for j, token in enumerate(reply):
                    pos = marker + j
                    if pos >= len(ids) or (j and ids[pos] != reply[j-1]):
                        break
                    if pos >= offset:
                        row = logits[b, pos-offset]
                        copy_mass = row.logsumexp(0) + log_odds
                        row[token] = torch.logaddexp(row[token], copy_mass)
        return logits
