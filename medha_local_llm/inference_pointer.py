"""Fifth optional readout for compositional inference and short English turns."""

from __future__ import annotations

import re

import torch
from torch import Tensor, nn
from torch.nn import functional as F

try:
    from .deduction import Propagator, clauses, comparison, implications, taxonomy
    from .recovery_pointer import BUCKETS, SLOTS, VALUE, Plan, RecoveryPointer, features, pack
except ImportError:
    from deduction import Propagator, clauses, comparison, implications, taxonomy
    from recovery_pointer import BUCKETS, SLOTS, VALUE, Plan, RecoveryPointer, features, pack

VERSION = 5
WIDTH = 64
VOCAB = 256
ABSTAIN, EARLIER, LATEST, RESPOND = range(4)


def terms(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def cues(kind: str, text: str) -> list[int]:
    words = ["slot" if word in SLOTS else word for word in terms(text)]
    if kind == "opening" and len(words) > 1 and words[0] in {"hi", "hey", "well", "okay", "ok", "yo", "wow"}:
        words = words[1:]
    # Unigrams transfer across questions. Ordered pairs preserve cues like 'end up'.
    pairs = [a + "xx" + b for a, b in zip(words, words[1:])]
    # Preserve declarative vs interrogative word order even when the last
    # value is entirely unseen. Limit this feature to the opening classifier.
    if kind == "opening" and "slot" in words and len(words) >= 4:
        pairs.extend("attribute" + word for word in terms(text) if word in SLOTS)
        pairs.append("start" + "xx".join(words[:3]))
        if text.rstrip(".!").split()[-1].istitle():
            pairs.append("propernoun")
    return features(kind, " ".join([*words, *pairs]))


class ShortReplies(nn.Module):
    """A selective recurrent language model. Decode in a subset of the same BPE vocabulary."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Embedding(BUCKETS + 1, WIDTH, padding_idx=0)
        self.intent = nn.Linear(WIDTH, 4)
        self.decoder = nn.GRU(WIDTH, WIDTH, batch_first=True)
        self.embed = nn.Embedding(VOCAB + 1, WIDTH)
        self.output = nn.Linear(WIDTH, VOCAB)
        self.register_buffer("token_ids", torch.full((VOCAB,), -1, dtype=torch.long))
        with torch.no_grad():
            self.encoder.weight.zero_()

    def encode(self, ids: Tensor) -> tuple[Tensor, Tensor]:
        x = F.dropout(self.encoder(ids), 0.25, training=self.training)
        h = (x.sum(1) / ids.ne(0).sum(1, keepdim=True).clamp_min(1).sqrt()).tanh()
        return h, self.intent(h)

    @torch.no_grad()
    def predict(self, kind: str, text: str) -> tuple[Tensor, float, int]:
        h, logits = self.encode(pack([cues(kind, text)], self.encoder.weight.device))
        p, index = logits.softmax(-1)[0].max(0)
        return h, float(p), int(index)

    @torch.no_grad()
    def respond(self, h: Tensor, eos: int) -> tuple[list[int], float] | None:
        state = h.unsqueeze(0)
        last = self.token_ids.new_full((1, 1), VOCAB)
        ids = []
        confidence = 1.0
        for _ in range(40):
            _, state = self.decoder(self.embed(last), state)
            prob, last = self.output(state[0]).softmax(-1).max(-1, keepdim=True)
            confidence = min(confidence, float(prob))
            token = int(self.token_ids[int(last)])
            if token == eos:
                return (ids, confidence) if ids else None
            if token < 0:
                return None
            ids.append(token)
        return None


def eligible(text: str) -> bool:
    return bool(terms(text)) and bool(re.fullmatch(r"[A-Za-z .,?!'\u2019-]{1,120}", text))


class InferencePointer(RecoveryPointer):
    def __init__(self, vocab):
        super().__init__(vocab)
        self.logic = Propagator()
        self.dialogue = ShortReplies()

    def _reply(self, kind: str, text: str) -> Plan | None:
        if not eligible(text):
            return None
        words = terms(text)
        # Quoting or asking about a social phrase is different from saying it.
        if set(words) & {"explain", "translate", "summarize", "define", "write", "quote", "meaning", "spell"}:
            return None
        if "?" in text or (SLOTS.intersection(words) and {"never", "not", "forget"}.intersection(words)):
            return None
        state, score, label = self.dialogue.predict(kind, text)
        if label != RESPOND or score < 0.97:
            return None
        result = self.dialogue.respond(state, self.vocab.eos_token_id)
        if result is None:
            return None
        ids, confidence = result
        if any(i >= self.vocab.pad_token_id for i in ids):
            return None
        return self._plan(self.vocab.decode(ids), score * confidence)

    @torch.no_grad()
    def select_field(self, text: str) -> Plan | None:
        if rule := implications(text):
            result = rule.solve(self.logic)
            return self._plan(*result) if result else None
        if parts := clauses(text):
            facts, query = parts
            # Adjacency and degree do not obey plain transitivity.
            if re.search(r"\b(immediately|directly|just|slightly|much|considerably|far)\b", text, re.I):
                return None
            problem = taxonomy(facts, query) or comparison(self, facts, query)
            if problem:
                result = problem.solve(self.logic)
                return self._plan(*result) if result else None
            return None
        prior = super().select_field(text)
        return prior or self._reply("opening", text)

    @torch.no_grad()
    def select_pair(self, first: str, second: str) -> Plan | None:
        if not eligible(first) or not eligible(second):
            return None
        if len(SLOTS.intersection(terms(first))) == 1:
            revision = self._reply("revision", second)
            if revision:
                return revision
        return self._followup(first, second)

    def _followup(self, previous: str, text: str) -> Plan | None:
        # Continue brief social exchanges only when both turns fit the same
        # conversation model. Leave unrelated task follow-ups to the decoder.
        if SLOTS.intersection(terms(text)) or not self._reply("opening", previous):
            return None
        return self._reply("opening", text)

    @torch.no_grad()
    def select(self, messages: tuple[str, str, str]) -> Plan | None:
        prior = super().select(messages)
        if prior or not all(eligible(text) for text in messages):
            return prior
        initial, update, question = messages
        if not SLOTS.intersection(terms(question)):
            return self._followup(update, question)
        topics = SLOTS.intersection(terms(initial))
        if len(topics) != 1 or SLOTS.intersection(terms(question)) != topics:
            return None
        if SLOTS.intersection(terms(update)) - topics:
            return None
        _, score, choice = self.dialogue.predict("recall", question)
        if choice not in (EARLIER, LATEST) or score < 0.90:
            return None
        # Reuse the parent's learned span extractor. Both turns must contain
        # an unambiguous value and the question must pick a single turn.
        values = []
        for message in (initial, update):
            matches = list(VALUE.finditer(message))
            if not 1 <= len(matches) <= 18:
                return None
            x = [features("gap", message[: m.start()] + " @ " + message[m.end() :]) for m in matches]
            logits = self.recall(pack(x, self.recall.emb.weight.device))
            odds = logits[:, 3] - logits[:, :3].logsumexp(-1)
            p, best = F.pad(odds, (1, 0)).softmax(0).max(0)
            if not int(best):
                return None
            score *= float(p)
            values.append(matches[int(best) - 1].group())
        return self._plan(values[choice - 1], score)
