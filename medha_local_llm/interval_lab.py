"""Wider positive integer ranges for the experimental validator model."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import random

import torch

from .coding_pilot import supervised_batch
from .coding_specialist import Request, SEED, evaluate, examples, summarize, varied_training
from .model import MedhaTransformer, load_checkpoint, save_checkpoint
from .tokenizer import ByteBPETokenizer


def transfer(items: list[Request], offset: int = 11) -> list[Request]:
    return [replace(t, low=t.low+offset, high=t.high+offset) for t in items]


def expanded_training(items: list[Request]) -> list[Request]:
    rng = random.Random(SEED+2)
    tasks = items.copy()
    # Reserve two entire bands of lower endpoints for tests of transfer.
    low_values = [v for v in range(11, 96) if v not in range(11, 16) and v not in range(53, 58)]
    for item in items:
        for _ in range(3):
            low = rng.choice(low_values)
            tasks.append(replace(item, low=low, high=rng.randrange(low+3, 100)))
    return tasks


def extend(model: MedhaTransformer, codec: ByteBPETokenizer, training: list[Request], steps: int) -> None:
    inputs, targets = supervised_batch(codec, training)
    if inputs.size(1) > model.config.block_size:
        raise ValueError("Training exceeds context window.")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0008)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.0001)
    rng = torch.Generator().manual_seed(SEED+3)
    for step in range(steps):
        indices = torch.randint(len(inputs), (12,), generator=rng)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(inputs[indices], targets[indices])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step % 300 == 0:
            print("step", step, "loss", round(loss.item(), 6), flush=True)


def train(base: Path, out: Path, steps: int = 1800) -> dict:
    """Measure loss of generality before and after continued training on wider intervals."""
    if not 1 <= steps <= 5000:
        raise ValueError("Expected 1 to 5000 steps.")
    out.mkdir(parents=True, exist_ok=False)
    model, codec = load_checkpoint(base, "cpu")
    initial, held = examples()
    training = expanded_training(varied_training(initial))
    tests = {"original": held, "offset_11": transfer(held), "offset_53": transfer(held, 53)}
    seen = {(t.low, t.high) for t in training}
    if any((t.low, t.high) in seen for group in tests.values() for t in group):
        raise ValueError("Evaluation and training intervals overlap.")

    def score(net: MedhaTransformer, tokenizer: ByteBPETokenizer) -> dict:
        return {key: summarize(tasks, evaluate(net, tokenizer, tasks)) for key, tasks in tests.items()}

    record = {
        "scope": "positive two-digit interval transfer plus original integer validators",
        "production_promotion_eligible": False, "steps": steps, "training_rows": len(training),
        "unique_intervals": len(seen), "dataset_seed": SEED+2, "sampler_seed": SEED+3,
        "base_sha256": hashlib.sha256(base.read_bytes()).hexdigest(),
        "training_sha256": hashlib.sha256(json.dumps([asdict(i) for i in training]).encode()).hexdigest(),
    }
    before = score(model, codec)
    extend(model, codec, training, steps)
    checkpoint = out / "intervals.pt"
    save_checkpoint(checkpoint, model, codec, training_state=record)
    restored, tokenizer = load_checkpoint(checkpoint, "cpu")
    report = {**record, "before": before, "after": score(restored, tokenizer),
              "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, required=True, help="Local adapted coding specialist")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--steps", type=int, default=1800)
    args = cli.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(train(args.base, args.out, args.steps)))
