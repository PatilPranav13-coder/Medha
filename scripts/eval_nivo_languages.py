"""Score next-token prediction on bounded, unseen text prefixes by source."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from itertools import islice
from pathlib import Path

import torch

from medha_local_llm.train import load_verified_checkpoint
from medha_local_llm.nivo_transfer import digest
from medha_local_llm.prepare_1b import normalize, records


@torch.inference_mode()
def evaluate(checkpoint: Path, corpus: Path) -> dict:
    model, tokenizer, identity = load_verified_checkpoint(checkpoint, torch.device("cpu"))
    source_digest = digest(corpus)
    model.eval()
    groups = defaultdict(lambda: {"examples": 0, "tokens": 0, "next_correct": 0, "nll": 0.0})
    for _, split, text, source, _ in records(corpus):
        if split != "test":
            continue
        # The first token is context only. EOS would be an artificial target
        # when the text is longer than one context window.
        ids = list(islice(tokenizer.iter_encode(normalize(text)), model.config.block_size + 1))
        if len(ids) < 2:
            continue
        tokens = torch.tensor([ids])
        logits, loss = model(tokens[:, :-1], tokens[:, 1:])
        if not math.isfinite(float(loss)):
            raise ValueError("Non-finite test loss.")
        group = groups[source]
        group["examples"] += 1
        group["tokens"] += len(ids) - 1
        group["next_correct"] += int((logits.argmax(dim=-1) == tokens[:, 1:]).sum())
        group["nll"] += float(loss) * (len(ids) - 1)
    if not groups:
        raise ValueError("No scorable test examples.")
    for group in groups.values():
        group["mean_loss"] = group["nll"] / group["tokens"]
    if digest(corpus) != source_digest:
        raise ValueError("Language corpus changed during evaluation.")
    return {"source_sha256": source_digest, "checkpoint_sha256": identity, "groups": dict(groups)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("corpus", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(evaluate(args.checkpoint, args.corpus), indent=2))
