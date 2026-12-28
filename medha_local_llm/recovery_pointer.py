"""Optional English preference recovery and bounded comparison reasoning."""

from __future__ import annotations

import math
import re
import zlib

import torch
from torch import Tensor, nn
from torch.nn import functional as F

try:
    from .column_math import EXPRESSION, ColumnCell
    from .field_pointer import FieldPointer
except ImportError:
    from column_math import EXPRESSION, ColumnCell
    from field_pointer import FieldPointer

VERSION = 4
BUCKETS = 4096
SLOTS = {"name", "day", "color", "city", "food", "sport", "month", "team", "drink", "pet"}
UNITS = {"voltage": "V", "amperage": "A", "power": "W"}
VALUE = re.compile(r"\b(?:[A-Za-z]+|[0-9]{1,4} [VAW])\b")
ENTITY = r"([A-Z][a-z]{0,18})"
RELATION = r"([a-z]+(?: [a-z]+){0,5})"
FACT = re.compile(rf"{ENTITY} is {RELATION} {ENTITY}")
ASK = re.compile(rf"Is {ENTITY} {RELATION} {ENTITY}\?")
# Limit supported comparison grammar. Polarity and family are learned separately.
MODIFIERS = {"slightly", "much", "considerably", "just", "immediately", "far", "directly"}
Plan = tuple[list[int], float]


def features(kind: str, text: str) -> list[int]:
    words = re.findall(r"[a-z]+|@", text.lower())
    keys = list(words)
    if "@" in words:
        i = words.index("@")
        # Tag the gap using neighbors only, independent of spelling and tokenization.
        keys = [f"{j - i}:{word}" for j, word in enumerate(["^", *words, "$"], -1) if 0 < abs(j - i) <= 2]
    return [1 + zlib.crc32(f"{kind}/{key}".encode()) % BUCKETS for key in keys]


def pack(rows: list[list[int]], device: torch.device | str = "cpu") -> Tensor:
    return nn.utils.rnn.pad_sequence([torch.tensor(row, dtype=torch.long) for row in rows], batch_first=True).to(device)


class Classifier(nn.Module):
    """Shared short-text classifier. Zero is an explicit abstention class."""

    def __init__(self, classes: int):
        super().__init__()
        self.emb = nn.Embedding(BUCKETS + 1, 24, padding_idx=0)
        self.output = nn.Linear(24, classes)
        with torch.no_grad():
            self.emb.weight.zero_()

    def forward(self, x: Tensor) -> Tensor:
        h = F.dropout(self.emb(x), 0.20, training=self.training)
        return self.output(h.sum(1) / x.ne(0).sum(1, keepdim=True).clamp_min(1).sqrt())

    def predict(self, rows: list[list[int]]) -> list[tuple[float, int]]:
        probs = self(pack(rows, self.emb.weight.device)).softmax(-1)
        p, labels = probs.max(1)
        return list(zip(p.tolist(), labels.tolist(), strict=True))


def infer_order(edges: list[tuple[str, str]], a: str, b: str) -> str:
    """Resolve strict order by reachability. Refuse to conclude from cycles."""
    paths = set(edges)
    for mid in {node for edge in edges for node in edge}:
        paths |= {(u, v) for u, x in paths if x == mid for y, v in paths if y == mid}
    if a == b or any(u == v for u, v in paths):
        return "Unknown"
    if (a, b) in paths:
        return "Yes"
    if (b, a) in paths:
        return "No"
    return "Unknown"


def normalized(text: str) -> str:
    parts = text.split()
    if parts[0] in MODIFIERS:
        parts = parts[1:]
    return " ".join(parts)


def predicate(text: str) -> list[int]:
    return features("relation", normalized(text))


class RecoveryPointer(FieldPointer):
    """Keep prior predictions and only use new heads on eligible unanswered requests."""

    def __init__(self, vocab):
        super().__init__(vocab)
        self.recall = Classifier(4)
        self.order = Classifier(13)
        # Keep multilingual and preference training reproducible when adding
        # the independently trained arithmetic module.
        with torch.random.fork_rng(devices=[]):
            self.column = ColumnCell()
        self.register_buffer("accepted_predicates", torch.zeros((32, 48), dtype=torch.uint8))

    def _plan(self, value: str, confidence: float) -> Plan | None:
        if not 0.90 <= confidence <= 1.0:
            return None
        tokens = self.vocab.encode(value, allow_special_tokens=False)
        if not tokens or any(t >= self.vocab.pad_token_id for t in tokens):
            return None
        p = min(confidence, 1 - 1e-6)
        return [*tokens, self.vocab.eos_token_id], math.log(p / (1 - p))

    @torch.no_grad()
    def select_field(self, text: str) -> Plan | None:
        if len(text) <= 120 and (expression := EXPRESSION.fullmatch(text.strip())):
            return self._plan(*self.column.solve(expression))
        prior = super().select_field(text)
        if prior is not None or len(text) > 400 or not text.endswith("?"):
            return prior
        parts = text.split(". ")
        if not 2 <= len(parts) <= 9:
            return None
        triples = []
        for i, part in enumerate(parts):
            match = (ASK if i == len(parts) - 1 else FACT).fullmatch(part)
            if not match:
                return None
            triples.append(match.groups())
        # Bound the grammar to whole phrases, not just a bag of known words.
        known = {bytes(row).rstrip(b"\0") for row in self.accepted_predicates.tolist()}
        if any(not rel or normalized(rel).encode() not in known - {b""} for _, rel, _ in triples):
            return None
        items = [predicate(rel) for _, rel, _ in triples]
        decisions = self.order.predict(items)
        confidence = min(p for p, _ in decisions)
        edges = []
        for (a, _, b), (_, label) in zip(triples, decisions, strict=True):
            # Adjacent classes are inverse directions of a single relation.
            if not label or (label - 1) // 2 != (decisions[-1][1] - 1) // 2:
                return None
            edges.append((a, b) if label % 2 else (b, a))
        a, b = edges.pop()
        return self._plan(infer_order(edges, a, b), confidence)

    @torch.no_grad()
    def select(self, messages: tuple[str, str, str]) -> Plan | None:
        previous = super().select(messages)
        if previous or any(len(m) > 125 or not m.isascii() for m in messages):
            return previous
        first, change, query = messages
        topic = set(re.findall("[a-z]+", query.lower()))
        common = topic.intersection(SLOTS, re.findall("[a-z]+", first.lower()))
        units = {unit for noun, unit in UNITS.items() if noun in topic}
        if len(common) + len(units) != 1:
            return None
        if any(re.search(r"[-+][0-9]|[0-9][.,/][0-9]", m) for m in (first, change)):
            return None
        proposals = []
        items = [features("ask", query)]
        for turn, message in enumerate((first, change), 1):
            for match in VALUE.finditer(message):
                value = match.group()
                if (common and value.isalpha()) or (" " in value and value.split()[-1] in units):
                    proposals.append((turn, value))
                    items.append(features("gap", message[: match.start()] + " @ " + message[match.end() :]))
        if not proposals or len(proposals) > 36:
            return None
        logits = self.recall(pack(items, self.recall.emb.weight.device))
        confidence, label = logits[0].softmax(0).max(0)
        index = int(label)
        if index not in (1, 2):
            return None
        # A turn contains at most one target. Normalize competing span odds
        # together, with a separate null option for missing or ambiguous values.
        odds = logits[1:, 3] - logits[1:, :3].logsumexp(-1)
        picks = []
        for turn in (1, 2):
            positions = [i for i, (which, _) in enumerate(proposals) if which == turn]
            p, best = F.pad(odds[positions], (1, 0)).softmax(0).max(0)
            if not int(best):
                return None
            picks.append(proposals[positions[int(best) - 1]][1])
            confidence = confidence * p
        return self._plan(picks[index - 1], float(confidence))
