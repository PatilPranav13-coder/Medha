"""Compare unassisted token predictions and greedy completions on the LM split."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_transfer import digest
from medha_local_llm.train_core import cache, examples, metrics, signature
from scripts.audit_depth import play_batch
from scripts.audit_reasoning import tasks


@torch.inference_mode()
def audit(path: Path) -> dict:
    net, tok = load_checkpoint(path, "cpu")
    net.word_pointer = None
    net.retained = None  # Use the same bare trunk for both loss and generation.
    net.eval()
    result = {"sha256": digest(path), "pointer": False, "groups": {}}
    groups = examples("test")
    groups["structured_transfer"] = [row for batch in tasks().values() for row in batch]
    for key, rows in groups.items():
        start = len(net.blocks) - 2
        scores = metrics(net, cache(net, tok, rows, start), start)
        # A truncated sequence without the end marker cannot count as a success.
        scores["sequences"] = len(rows)
        scores["sha256"] = signature(rows)
        scores["exact"] = sum(a for a, _, _ in play_batch(net, tok, rows))
        result["groups"][key] = scores
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps([audit(Path(p)) for p in sys.argv[1:]], indent=2))
