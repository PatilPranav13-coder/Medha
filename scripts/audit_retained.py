"""Compare bare generation with learned routing, without the optional answer readout."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_transfer import digest
from medha_local_llm.retain_data import extended
from medha_local_llm.train import chat_batch
from medha_local_llm.train_core import examples, signature
from scripts.audit_depth import play_batch
from scripts.audit_reasoning import tasks


@torch.inference_mode()
def measure(net, tok, groups) -> dict:
    if net.word_pointer is not None:
        raise ValueError("Disable the readout for an unassisted comparison.")
    results = {}
    flat = [r for rows in groups.values() for r in rows]
    generated = iter(play_batch(net, tok, flat))
    for key, rows in groups.items():
        n = correct = selected = 0
        loss = 0.0
        for j in range(0, len(rows), 16):
            x, y, m = chat_batch(tok, rows[j : j + 16], net.config.block_size)
            scores, value = net(x, targets=y.masked_fill(~m, -100), supervised_only=True)
            n += int(m.sum())
            correct += int((scores.argmax(-1) == y[m]).sum())
            loss += float(value) * int(m.sum())
            if net.retained is not None:
                selected += int((net.retained.route(x).squeeze(-1) & m).any(1).sum())
        matches = [next(generated)[0] for _ in rows]
        results[key] = dict(
            tokens=n,
            correct=correct,
            loss=loss / n,
            exact=sum(matches),
            sequences=len(rows),
            selected=selected,
            sha256=signature(rows),
            matches=matches,
        )
        print(key, sum(matches), len(rows), selected, file=sys.stderr, flush=True)
    return results


def audit(path: Path) -> dict:
    net, tok = load_checkpoint(path, "cpu")
    net.word_pointer = None
    groups = examples("test")
    groups["structured_transfer"] = [r for batch in tasks().values() for r in batch]
    groups.update(extended("test"))
    result = {"sha256": digest(path)}
    if net.retained is not None:
        result["routed"] = measure(net, tok, groups)
        net.retained = None
    result["bare"] = measure(net, tok, groups)
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps([audit(Path(p)) for p in sys.argv[1:]], indent=2))
