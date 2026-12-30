"""Stress the numerical specialist independently of text generation or intent parsing."""

import argparse
import json
import random
from pathlib import Path

import torch

from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_transfer import digest
from medha_local_llm.phase1 import Equation, PhasePointer, Product, verify


def samples(seed: int):
    rng = random.Random(seed)
    for width in range(1, 7):
        limit = 10**width - 1
        for i in range(40):
            a = limit if i < 2 else rng.randint(limit // 10 + 1, limit)
            b = (limit, 0)[i] if i < 2 else rng.randint(limit // 10 + 1, limit)
            extra = 0 if i % 2 == 0 else rng.randint(1, 999999)
            yield f"product_{width}_digits", Product(a, b, extra), str(a * b + extra)
    for i in range(120):
        a = rng.randint(2, 999)
        b = rng.randint(0, 999)
        yield "division", Equation(a, 0, a * b), str(b)
        offset = rng.randint(0, 999999 - a * b)
        if i % 2:
            yield "negative_root", Equation(a, offset + a * b, offset), str(-b)
        else:
            yield "nonnegative_root", Equation(a, offset, offset + a * b), str(b)
        yield "nonintegral", Equation(a, 0, a * b + 1), None


@torch.inference_mode()
def evaluate(checkpoint: Path, seed: int) -> dict:
    net, _ = load_checkpoint(checkpoint, "cpu")
    expert = net.word_pointer
    if not isinstance(expert, PhasePointer):
        raise ValueError("Expected a Phase 1 checkpoint.")
    scores = {}
    for label, task, target in samples(seed):
        row = scores.setdefault(label, dict(total=0, correct=0, declined=0, accepted_errors=0))
        row["total"] += 1
        proposal = expert.propose(task)
        if proposal is None:
            row["declined"] += 1
            row["correct"] += int(target is None)
        else:
            answer, _ = proposal
            row["correct"] += int(answer == target)
            row["accepted_errors"] += int(answer != target and verify(task, answer))
    return dict(sha256=digest(checkpoint), seed=seed, scores=scores)


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--seed", type=int, default=74151)
    args = p.parse_args()
    print(json.dumps(evaluate(args.checkpoint, args.seed), indent=2))
