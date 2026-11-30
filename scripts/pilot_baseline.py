"""Compare a saved Medha pilot with a train-only unigram on identical validation targets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from medha_local_llm.model import load_checkpoint
from medha_local_llm.pretrain_1b import batch, load_dataset


def compare(data: Path, checkpoint: Path, *, sequence: int, micro_batch: int,
            eval_batches: int, seed: int) -> dict:
    if min(sequence, micro_batch, eval_batches) < 1:
        raise ValueError("Sequence length, batch size and number of batches must be positive.")
    tokenizer, splits, _ = load_dataset(data, sequence)
    model, saved_tokenizer = load_checkpoint(checkpoint, "cpu")
    if tokenizer.state() != saved_tokenizer.state():
        raise ValueError("The export tokenizer differs from the training corpus tokenizer.")
    # Chunking avoids materializing a large int64 copy of a memory-mapped stream.
    counts = torch.ones(tokenizer.vocab_size, dtype=torch.float64)
    for chunk in splits["train"].split(65536):
        counts += torch.bincount(chunk.long(), minlength=tokenizer.vocab_size)
    costs = -(counts / counts.sum()).log()
    generator = torch.Generator().manual_seed(seed + 2)
    model_total = baseline_total = 0.0
    with torch.inference_mode():
        for _ in range(eval_batches):
            inputs, targets = batch(splits["validation"], sequence, micro_batch, generator, torch.device("cpu"))
            _, loss = model(inputs, targets)
            model_total += float(loss)
            baseline_total += float(costs[targets].mean())
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "validation_targets": eval_batches * sequence * micro_batch,
        "model_loss_nats": model_total / eval_batches,
        "add_one_unigram_loss_nats": baseline_total / eval_batches,
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--sequence", type=int, required=True)
    cli.add_argument("--micro-batch", type=int, required=True)
    cli.add_argument("--eval-batches", type=int, required=True)
    cli.add_argument("--seed", type=int, required=True)
    print(json.dumps(compare(**vars(cli.parse_args())), indent=2))


if __name__ == "__main__":
    main()
