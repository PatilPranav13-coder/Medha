"""Optional v6 readout. Resolve short problems and vary a reply using its causal prefix."""

from __future__ import annotations

import re

import torch
from torch import Tensor, nn
from torch.nn import functional as F

try:
    from .english import parse
    from .inference_pointer import InferencePointer, eligible, terms
    from .recovery_pointer import BUCKETS, SLOTS, Classifier, Plan, features, pack
except ImportError:
    from english import parse
    from inference_pointer import InferencePointer, eligible, terms
    from recovery_pointer import BUCKETS, SLOTS, Classifier, Plan, features, pack

VERSION = 6
FAMILIES = 7
VARIANTS = 5
WIDTH = 64
TOKENS = 512
LIMIT = 40


def signals(text: str) -> list[int]:
    # Keep content and negation while removing discourse markers that
    # otherwise outweigh a short phrase.
    words = [
        w
        for w in terms(text)
        if w not in {"really", "totally", "kinda", "pretty", "very", "ugh", "so", "just", "well", "ok"}
    ]
    if len(words) > 1 and words[0] in {"hey", "wow", "sorry"}:
        words = words[1:]
    return features("casual", " ".join([*words, *[a + "xx" + b for a, b in zip(words, words[1:])]]))


class Dialogue(nn.Module):
    """Learn intent and phrasing preferences and decode their shared latent codes."""

    def __init__(self):
        super().__init__()
        self.inputs = nn.Embedding(BUCKETS + 1, WIDTH, padding_idx=0)
        self.intent = nn.Linear(WIDTH, FAMILIES + 1)
        self.style = nn.Linear(WIDTH, FAMILIES * VARIANTS)
        self.codes = nn.Embedding(FAMILIES * VARIANTS, WIDTH)
        self.embed = nn.Embedding(TOKENS + 1, WIDTH)
        self.decoder = nn.GRU(WIDTH, WIDTH, batch_first=True)
        self.output = nn.Linear(WIDTH, TOKENS)
        self.register_buffer("token_ids", torch.full((TOKENS,), -1, dtype=torch.long))
        with torch.no_grad():
            self.inputs.weight.zero_()

    def score(self, x: Tensor) -> tuple[Tensor, Tensor]:
        vectors = F.dropout(self.inputs(x), 0.2, self.training)
        h = (vectors.sum(1) / x.ne(0).sum(1, keepdim=True).clamp_min(1).sqrt()).tanh()
        return self.intent(h), self.style(h).view(-1, FAMILIES, VARIANTS)

    def generate(self, code: int, eos: int) -> tuple[list[int], float] | None:
        state = self.codes.weight[code].view(1, 1, -1)
        word = self.token_ids.new_full((1, 1), TOKENS)
        ids = []
        confidence = 1.0
        for _ in range(LIMIT):
            _, state = self.decoder(self.embed(word), state)
            prob, word = self.output(state[0]).softmax(-1).max(-1, keepdim=True)
            token = int(self.token_ids[int(word)])
            confidence = min(confidence, float(prob))
            if token == eos:
                return (ids, confidence) if ids else None
            if token < 0:
                return None
            ids.append(token)
        return None


# Only general alternatives can replace an earlier answer. A topical greeting,
# for example, might incorrectly assume time of day on a repeated turn.
ALTERNATIVES = ((0, 1, 2, 4), (0, 1, 2, 4), (0, 1, 2, 4), (0, 1, 3), (0, 2, 4), (0, 1, 4), (0, 1, 2, 3, 4))


class ConversationPointer(InferencePointer):
    def __init__(self, vocab):
        super().__init__(vocab)
        self.speed = Classifier(3)
        self.social = Dialogue()

    @torch.no_grad()
    def chat(self, text: str, history: tuple[tuple[int, ...], ...]) -> Plan | None:
        words = terms(text)
        if not eligible(text) or len(words) > 12 or (SLOTS - {"day"}).intersection(words):
            return None
        if set(words) & {
            "translate",
            "explain",
            "define",
            "quote",
            "tell",
            "write",
            "meaning",
            "spell",
            "summarize",
            "why",
            "who",
            "fix",
            "code",
            "weather",
            "never",
            "failed",
        }:
            return None
        if "but" in words and words[:2] != ["sorry", "but"]:
            return None
        if "day" in words and ("my" in words or "chosen" in words or "pick" in words):
            return None
        if "?" in text and not re.fullmatch(r"(?:hey |hi )?can we (?:chat|talk)\?", text, re.I):
            return None
        if any(neg in words for neg in ("not", "didn", "wasn")) and not {"understand", "following", "get"} & set(words):
            return None
        family, style = self.social.score(pack([signals(text)], self.social.token_ids.device))
        prob, label = family[0].softmax(0).max(0)
        if int(label) == 0 or float(prob) < 0.94:
            return None
        group = int(label) - 1
        # Historical assistant tokens only veto duplicates. They cannot supply
        # user facts or new reply text. Ignore punctuation and case in comparisons.
        used = {tuple(terms(self.vocab.decode(list(ids)))) for ids in history}
        for rank, variant in enumerate(style[0, group].argsort(descending=True).tolist()):
            if rank and variant not in ALTERNATIVES[group]:
                continue
            output = self.social.generate(group * VARIANTS + variant, self.vocab.eos_token_id)
            if output is None:
                continue
            ids, confidence = output
            if any(t >= self.vocab.pad_token_id for t in ids):
                return None
            reply = self.vocab.decode(ids)
            if tuple(terms(reply)) not in used:
                return self._plan(reply, float(prob) * confidence)
        return None

    def _reply(self, kind: str, text: str) -> Plan | None:
        # Reserve v5's acknowledgments for preference edits. Its generic
        # one-answer fallback would undo a decision to skip a duplicate.
        if kind == "opening" and not SLOTS.intersection(terms(text)):
            return None
        return super()._reply(kind, text)

    @torch.no_grad()
    def select_field(self, text: str) -> Plan | None:
        return self.select_history((text,), ())

    @torch.no_grad()
    def select_history(self, messages: tuple[str, ...], history: tuple[tuple[int, ...], ...]) -> Plan | None:
        text = messages[-1]
        problem = parse(text, self.speed)
        if isinstance(problem, str):
            return self._plan(problem, 1.0)
        if problem:
            result = problem.solve(self.logic)
            return self._plan(*result) if result else None
        if plan := self.chat(text, history):
            return plan
        if len(messages) == 1:
            return super().select_field(text)
        if len(messages) == 2:
            return self.select_pair(*messages)
        return self.select(messages[-3:])
