"""Bounded continuation of the 100-block CPU pilot with multilingual supervision."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from medha_local_llm import depth_tune, local_examples, recall_data, train, transfer_data
from medha_local_llm.deepen import DEPTH, activity
from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_pilot import serialize
from medha_local_llm.nivo_transfer import digest


def tune(
    source: Path, out: Path, steps: int = 320, rate: float = 0.00016, *, legacy_starter: bool = False
) -> dict:
    if steps <= 0 or not 0 < rate < 1:
        raise ValueError("Use positive steps and a rate between zero and one.")
    before = digest(source)
    net, vocab = load_checkpoint(source, "cpu")
    if len(net.blocks) != DEPTH or net.word_pointer is None or not vocab.digit_bytes:
        raise ValueError("Use the 100-block dialogue checkpoint with a pointer and decimal tokenizer.")
    rows = local_examples.practice(legacy_starter=legacy_starter)
    _, valid = transfer_data.dialogue_datasets()
    recall_data.validate(rows, valid)
    out.mkdir(parents=True, exist_ok=False)
    raw = serialize(rows)
    (out / "train.jsonl").write_bytes(raw)
    (out / "validation.jsonl").write_bytes(serialize(valid))
    start = DEPTH - 2
    net.requires_grad_(False)
    net.blocks[start:].requires_grad_(True)
    x, y, mask = train.chat_batch(vocab, rows, net.config.block_size)
    held = train.chat_batch(vocab, valid, net.config.block_size)
    print(f"Caching {start} layers for {len(rows)} training and {len(valid)} validation inputs.", flush=True)
    params = list(net.blocks[start:].parameters())
    opt = torch.optim.AdamW(params, lr=rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=rate / 10)

    def cache(data: tuple[torch.Tensor, ...]) -> torch.Tensor:
        # Trailing padding cannot affect earlier hidden states under causal attention.
        features = []
        for batch, active in zip(data[0].split(32), data[2].split(32), strict=True):
            width = int(torch.where(active)[1].max()) + 1
            h = depth_tune.cache_prefix(net, batch[:, :width], start)
            features.append(F.pad(h, (0, 0, 0, batch.size(1) - width)))
        return torch.cat(features)

    training = cache((x, y, mask))
    validation = cache(held)

    def loss(h: torch.Tensor, labels: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        width = int(torch.where(active)[1].max()) + 1
        h = h[:, :width]
        for block in net.blocks[start:]:
            h, _ = block(h)
        logits = net.lm_head(net.norm(h[active[:, :width]]))
        return F.cross_entropy(logits, labels[active])

    @torch.no_grad()
    def validate() -> float:
        net.eval()
        total = 0.0
        for h, labels, active in zip(validation.split(16), held[1].split(16), held[2].split(16), strict=True):
            total += float(loss(h, labels, active)) * int(active.sum())
        return total / int(held[2].sum())

    torch.manual_seed(42)
    curve = [{"step": 0, "loss": validate()}]
    seen = 0
    for i in range(1, steps + 1):
        net.blocks[start:].train()
        idx = torch.randint(len(rows), (16,))
        seen += int(mask[idx].sum())
        opt.zero_grad(set_to_none=True)
        value = loss(training[idx], y[idx], mask[idx])
        value.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i == steps or i % 80 == 0:
            curve.append({"step": i, "loss": validate()})
            print(f"Step {i} validation loss {curve[-1]['loss']:.6f}", flush=True)
    probe = held[0][:4, :24]
    changes = activity(net, probe)
    if not all(rms > 0 for rms in changes) or not all(torch.isfinite(p).all() for p in net.parameters()):
        raise ValueError("Inactive layer or non-finite weights.")
    state = {
        "warm_start_sha256": before,
        "steps": steps,
        "batch_size": 16,
        "seed": 42,
        "rate": rate,
        "examples": len(rows),
        "validation_examples": len(valid),
        "corpus_sha256": hashlib.sha256(raw).hexdigest(),
        "validation_sha256": digest(out / "validation.jsonl"),
        "validation": curve,
        "block_rms": changes,
        "frozen_prefix": start,
        "depth": DEPTH,
        "supervised_targets_seen": seen,
        "trained_parameters": sum(p.numel() for p in params),
    }
    if digest(source) != before:
        raise ValueError("Source checkpoint changed.")
    path = out / "nivo-local.pt"
    train._publish(path, net, vocab, False, state)
    restored, tokenizer = load_checkpoint(path, "cpu")
    if tokenizer.state() != vocab.state() or len(restored.blocks) != DEPTH:
        raise ValueError("Checkpoint verification failed.")
    with torch.inference_mode():
        torch.testing.assert_close(restored(probe)[0], net(probe)[0])
    return {"training": state, "checkpoint_sha256": digest(path)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--learning-rate", type=float, default=0.00016)
    parser.add_argument(
        "--legacy-starter", action="store_true", help="Reproduce the original Nivo starter replies from PR 87."
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = tune(args.source, args.out, args.steps, args.learning_rate, legacy_starter=args.legacy_starter)
    with (args.out / "training.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
