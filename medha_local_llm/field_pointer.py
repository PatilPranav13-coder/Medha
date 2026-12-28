"""Single-turn extraction from numeric fields and short quoted labels."""

from __future__ import annotations
import math
import re
import string
import torch
from torch import Tensor, nn
from torch.nn import functional as F

try:
    from .span_pointer import SpanPointer, BUCKETS, query_ids
except ImportError:
    from span_pointer import SpanPointer, BUCKETS, query_ids

VERSION = 3
FIELD = re.compile(r'"([^"\r\n]{1,32})"|[0-9]+')
SYMBOLS = ("", *string.punctuation)


def fields(text: str) -> tuple[list[str], list[int]] | None:
    if not text or len(text) > 180 or re.search(r"[-+−][0-9]|[0-9][.,/][0-9]", text):
        return None
    found = list(FIELD.finditer(text))
    if not 1 <= len(found) <= 3:
        return None
    values = [m.group(1) or m.group() for m in found]
    if any(len(v) > 32 or not all(c.isalpha() or c.isdecimal() or c == " " for c in v) for v in values):
        return None
    template = FIELD.sub(" v ", text)
    if '"' in template or not FIELD.sub("", text).strip():
        return None
    ids = query_ids(template)
    return (values, ids) if ids else None


class FieldPointer(SpanPointer):
    """Predict which field to copy and which optional punctuation surrounds it."""

    def __init__(self, vocab):
        super().__init__(vocab)
        self.field_grams = nn.Embedding(BUCKETS + 1, 24, padding_idx=0)
        self.action = nn.Linear(24, 4)
        self.wrap = nn.Linear(24, 2 * len(SYMBOLS))
        with torch.no_grad():
            self.field_grams.weight.normal_(std=0.03)
            self.field_grams.weight[0].zero_()

    def field_logits(self, ids: Tensor) -> tuple[Tensor, Tensor]:
        v = F.dropout(self.field_grams(ids), 0.3, self.training)
        pooled = v.sum(1) / ids.ne(0).sum(1, keepdim=True).clamp_min(1).sqrt()
        return self.action(pooled), self.wrap(pooled).reshape(-1, 2, len(SYMBOLS))

    @torch.no_grad()
    def select_field(self, text: str) -> tuple[list[int], float] | None:
        item = fields(text)
        if not item:
            return None
        values, ids = item
        action, wrap = self.field_logits(torch.tensor([ids], device=self.field_grams.weight.device))
        p, index = action.softmax(-1)[0].max(0)
        q, symbols = wrap.softmax(-1)[0].max(1)
        probability = float(p * q.prod())
        if not 1 <= int(index) <= len(values) or not 0.90 <= probability <= 1.0:
            return None
        value = SYMBOLS[int(symbols[0])] + values[int(index) - 1] + SYMBOLS[int(symbols[1])]
        tokens = self.vocab.encode(value, allow_special_tokens=False)
        if not tokens or any(i >= self.vocab.pad_token_id for i in tokens):
            return None
        mass = min(probability, 1.0 - 1e-6)
        return [*tokens, self.vocab.eos_token_id], math.log(mass / (1.0 - mass))
