"""Fit a small CPU classifier on pairs that differ in whether a calculation is justified.

This is an offline experiment. It can veto a formula from an existing planner,
but cannot change a number, authorize a new formula or bypass unit checks.
"""

from __future__ import annotations

import math
import unicodedata
from collections import Counter
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .science_planner import SciencePlanner, features

Pair = tuple[str, str]
HIDDEN = 16
MAX_TERMS = 16384
FORMAT = "medha-paired-evidence-v1"


def masked_features(question: str) -> tuple[str, ...]:
    """Normalize decimal scripts before the shared encoder masks numeric values."""
    return features("".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in question))


def _score(model: nn.Module, row: Tensor) -> float:
    # Match the single-row inference operation exactly. Matrix multiplication
    # in batches can round a borderline example to the other side of the cutoff.
    return model(row.reshape(1, -1)).item() if row.any() else -math.inf


def _examples(pairs: list[Pair]) -> list[tuple[str, ...]]:
    if not pairs or any(len(pair) != 2 for pair in pairs):
        raise ValueError("Supply pairs in supported, insufficient order.")
    result = []
    for pair in pairs:
        for question in pair:
            if not isinstance(question, str) or not question.strip() or len(question) > 4096:
                raise ValueError("Invalid evidence prompt.")
            result.append(masked_features(question))
    # Number substitutions are the same example. Counting them twice would
    # overstate the size of both the fit and the calibration sample.
    if not all(result) or len(set(result)) != len(result):
        raise ValueError("Empty or repeated number-masked example.")
    return result


def _network(width: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(width, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, 1))


def _encode(docs: list[tuple[str, ...]], index: dict[str, int]) -> Tensor:
    x = torch.zeros(len(docs), len(index))
    for row, terms in enumerate(docs):
        cols = [index[t] for t in terms if t in index]
        if cols:
            x[row, cols] = 1.0 / math.sqrt(len(cols))
    return x


def _cutoff(scores: Tensor) -> float:
    # Calibration sees no evaluation examples. At least nine in ten complete
    # questions must survive. Prefer fewer false accepts and then more recall.
    good, bad = scores[::2], scores[1::2]
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite calibration scores.")
    minimum = math.ceil(0.9 * len(good))
    choices = [
        (int((bad >= limit).sum()), -int((good >= limit).sum()), -limit)
        for limit in good.tolist() if limit > torch.finfo(scores.dtype).min and int((good >= limit).sum()) >= minimum
    ]
    return -min(choices)[2]


class EvidenceHead:
    """Native text model with a decision threshold learned on separate data."""

    def __init__(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or state.get("format") != FORMAT:
            raise ValueError("Unknown evidence model format.")
        vocabulary = state.get("terms")
        if (not isinstance(vocabulary, list) or not 1 <= len(vocabulary) <= MAX_TERMS
                or not all(isinstance(t, str) and t for t in vocabulary)
                or vocabulary != sorted(set(vocabulary))):
            raise ValueError("Invalid evidence vocabulary.")
        self.index = {t: i for i, t in enumerate(vocabulary)}
        limit = state.get("threshold")
        if type(limit) is not float or not math.isfinite(limit):
            raise ValueError("Invalid evidence threshold.")
        self.threshold = limit
        # Loading a second verifier should not perturb decoder sampling.
        with torch.random.fork_rng(devices=[]):
            self.model = _network(len(self.index)).eval()
        expected = self.model.state_dict()
        weights = state.get("weights")
        if not isinstance(weights, dict) or weights.keys() != expected.keys():
            raise ValueError("Incomplete evidence weights.")
        for key, tensor in weights.items():
            if (not isinstance(tensor, Tensor) or tensor.shape != expected[key].shape
                    or tensor.layout != torch.strided or tensor.device.type != "cpu"
                    or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all()):
                raise ValueError("Invalid evidence weights.")
        self.model.load_state_dict(weights, strict=True)

    @classmethod
    def fit(cls, training: list[Pair], development: list[Pair]) -> EvidenceHead:
        train, dev = _examples(training), _examples(development)
        if set(train).intersection(dev):
            raise ValueError("Calibration overlaps training after masking numbers.")
        # Learn from recurring *contrasts*. Shared topic names and units should
        # not win merely because they occur in every example of a family.
        changes: Counter[str] = Counter()
        for positive, negative in zip(train[::2], train[1::2], strict=True):
            changes.update(set(positive) ^ set(negative))
        terms = sorted(t for t, n in changes.items() if n >= 2)
        if not 1 <= len(terms) <= MAX_TERMS:
            raise ValueError("Need recurring contrasts within the vocabulary limit.")
        index = {t: i for i, t in enumerate(terms)}
        x, valid = _encode(train, index), _encode(dev, index)
        if int(valid.any(dim=1)[::2].sum()) < math.ceil(0.9 * len(development)):
            raise ValueError("Calibration lacks coverage for supported examples.")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(4187)
            model = _network(len(index))
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.015, weight_decay=0.03)
            targets = torch.tensor([1.0, 0.0] * len(training))
            for _ in range(45):
                scores = model(x).flatten()
                # Ranking discourages solving the task via topic frequency.
                margin = scores[::2] - scores[1::2]
                loss = F.binary_cross_entropy_with_logits(scores, targets) + F.softplus(-margin).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        with torch.inference_mode():
            scores = torch.tensor([_score(model, row) for row in valid])
            scores[~valid.any(dim=1)] = torch.finfo(scores.dtype).min
            threshold = _cutoff(scores)
        return cls({"format": FORMAT, "terms": terms, "weights": model.state_dict(), "threshold": threshold})

    def state_dict(self) -> dict[str, Any]:
        return {"format": FORMAT, "terms": list(self.index), "threshold": self.threshold,
                "weights": self.model.state_dict()}

    @torch.inference_mode()
    def supports(self, question: str) -> bool:
        if not question or len(question) > 4096:
            return False
        x = _encode([masked_features(question)], self.index)
        score = _score(self.model, x)
        return math.isfinite(score) and score >= self.threshold


class FilteredPlanner:
    """Use only with UnifiedMedha.checked_answer, which abstains on a rejected plan."""

    def __init__(self, planner: SciencePlanner, evidence: EvidenceHead) -> None:
        self.planner = planner
        self.evidence = evidence

    def propose(self, question: str) -> dict:
        plan = self.planner.propose(question)
        if plan["accepted"] and plan["source"] == "learned_formula" and not self.evidence.supports(question):
            return {"accepted": False, "source": "insufficient_inputs"}
        return plan
