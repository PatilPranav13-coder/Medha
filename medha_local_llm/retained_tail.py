"""Keep a reference path through the last six blocks and route by user prefix."""

from __future__ import annotations

import re
import zlib
from collections.abc import Iterator
from copy import deepcopy

import torch
from torch import Tensor, nn

try:
    from .recovery_pointer import BUCKETS, Classifier
except ImportError:
    from recovery_pointer import BUCKETS, Classifier

VERSION = 1
DEPTH = 6
THRESHOLD = 0.985


def cues(text: str, *, structure: bool = True) -> list[int]:
    raw = re.findall(r"\w+|[.?,!]", text)
    words = [t.casefold() for t in raw]
    if not words:
        return []
    terms = ["^", *words, "$"]
    keys = words + [a + " " + b for a, b in zip(terms, terms[1:])]
    for i, word in enumerate(words):
        if i == 0 or words[i - 1] in (".", ",", "?"):
            keys.append("start " + word)
    keys += [f"questions {words.count('?')}", f"sentences {words.count('.')}", f"ascii {text.isascii()}"]
    if structure:
        shape = ["D" if t.isdecimal() else "N" if t.istitle() else "w" if t.isalnum() else t for t in raw]
        if "." in words[:-1]:
            # Repeated terms share an index. Transfer across proper names
            # without encoding a vocabulary of entities or answer choices.
            seen = {}
            slots = [seen.setdefault(w, len(seen)) for w in words]
            keys = ["shape " + "".join(shape), "pattern " + str(slots)]
            for j in range(len(words) - 1):
                keys.extend([f"at {j} {shape[j]} {slots[j]}", f"pair {j} {shape[j]} {shape[j + 1]}"])
                if words[j] == ".":
                    keys.append("next " + words[j + 1])
                elif words[j] in (",", "?"):
                    keys.append("break " + str(j))
            keys += ["punctuation " + "".join(w for w in words if w in ".?,!")]
        else:
            keys += ["shape " + "".join(shape)]
    return [1 + zlib.crc32(("scope/" + k).encode()) % BUCKETS for k in keys]


class RetainedTail(nn.Module):
    """A frozen reference path. The shared prefix has no duplicate parameters."""

    def __init__(self, blocks: nn.ModuleList, tokenizer):
        super().__init__()
        if len(blocks) < DEPTH or tokenizer.version != 3:
            raise ValueError("Routing needs at least six blocks and a v3 tokenizer.")
        self.vocab = tokenizer
        self.blocks = deepcopy(blocks[-DEPTH:]).requires_grad_(False)
        self.gate = Classifier(2)

    def segments(self, ids: list[int]) -> Iterator[tuple[int, int, list[int]]]:
        """Yield an assistant span and the preceding user tokens only."""
        tok = self.vocab
        if not ids or ids[0] != tok.bos_token_id:
            return
        user, assistant, system = (tok.special_token_ids[k] for k in ("<user>", "<assistant>", "<system>"))
        expected = user
        start = 0
        answer = None
        for i, token in enumerate(ids[1:], 1):
            if token < tok.pad_token_id:
                continue
            if answer is not None:
                yield answer, i, ids[start:answer]
                answer = None
            if i == 1 and token == system:
                continue
            if token != expected:
                return
            if token == user:
                start = i + 1
                expected = assistant
            else:
                answer = i
                expected = user
        if answer is not None:
            yield answer, len(ids), ids[start:answer]

    @torch.no_grad()
    def route(self, tokens: Tensor, offset: int = 0) -> Tensor:
        mask = torch.zeros(tokens.shape, dtype=torch.bool, device=tokens.device)
        spans = []
        rows = []
        for i, ids in enumerate(tokens.tolist()):
            for start, end, request in self.segments(ids):
                if end <= offset:
                    continue
                features = cues(self.vocab.decode(request))
                if features:
                    rows.append(features)
                    spans.append((i, start, end))
        if rows:
            for (i, start, end), (prob, label) in zip(spans, self.gate.predict(rows), strict=True):
                if label == 1 and prob >= THRESHOLD:
                    mask[i, start:end] = True
        return mask[:, offset:, None]
