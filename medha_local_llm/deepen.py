"""Function-preserving depth expansion and bounded CPU training of the added residual blocks."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch

from medha_local_llm import train
from medha_local_llm.model import MedhaTransformer, load_checkpoint
from medha_local_llm.nivo_transfer import digest

DEPTH = 100


@torch.no_grad()
def expand(source: MedhaTransformer, depth: int = DEPTH) -> MedhaTransformer:
    """Keep the learned output block last. New attention and MLP paths start at zero."""
    if depth <= len(source.blocks):
        raise ValueError("Target depth must exceed the current depth.")
    if getattr(source, "word_pointer", None) is not None:
        raise ValueError("Expand the decoder before attaching a word pointer.")
    net = MedhaTransformer(replace(source.config, n_layers=depth))
    for name in ("token_embedding", "lm_head", "norm"):
        getattr(net, name).load_state_dict(getattr(source, name).state_dict())
    for i, block in enumerate(source.blocks[:-1]):
        net.blocks[i].load_state_dict(block.state_dict())
    net.blocks[-1].load_state_dict(source.blocks[-1].state_dict())
    net.requires_grad_(False)
    for block in net.blocks[len(source.blocks)-1:-1]:
        # Independent Q/K/V and MLP inputs break symmetry after the first update.
        block.attention.out_proj.weight.zero_()
        block.feed_forward.down_proj.weight.zero_()
        block.requires_grad_(True)
    return net


@torch.no_grad()
def activity(net: MedhaTransformer, sample: torch.Tensor) -> list[float]:
    """Measure each residual block's RMS change across the same probe batch."""
    net.eval()
    hidden = net.token_embedding(sample)
    changes = []
    for block in net.blocks:
        updated, _ = block(hidden)
        changes.append(float((updated - hidden).square().mean().sqrt()))
        hidden = updated
    return changes


def deepen(parent: Path, out: Path, *, steps: int = 48, rate: float = 0.00002) -> dict:
    if steps < 2 or not 0 < rate < 1:
        raise ValueError("Use at least two updates and a learning rate between zero and one.")
    torch.manual_seed(42)
    before = digest(parent)
    source, vocab = load_checkpoint(parent, "cpu")
    meta = torch.load(parent, map_location="cpu", weights_only=True)["training"]
    parts = []
    for file, key in (("train.jsonl", "corpus_sha256"), ("validation.jsonl", "validation_sha256")):
        raw = parent.with_name(file).read_bytes()
        if hashlib.sha256(raw).hexdigest() != meta[key]:
            raise ValueError("Corpus does not match the parent checkpoint.")
        parts.append(train.parse_jsonl(raw.decode("utf-8")))
    rows, valid = parts
    train.check_splits(rows, valid)
    out.mkdir(parents=True, exist_ok=False)
    net = expand(source).eval()
    x, y, mask = train.chat_batch(vocab, rows, net.config.block_size)
    y.masked_fill_(~mask, -100)
    # Only training data is used in gradient updates. Subsample validation at
    # fixed intervals to keep the 100-block CPU check inexpensive.
    held = train.chat_batch(vocab, valid[::16], net.config.block_size)
    probe = held[0][:4, :24]
    with torch.no_grad():
        torch.testing.assert_close(net(probe)[0], source(probe)[0], rtol=0, atol=0)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=rate/10)
    initial = train.validation_loss(net, held, torch.device("cpu"), 8)
    net.train()
    seen = 0
    for i in range(steps):
        idx = torch.randint(len(rows), (8,))
        length = int(torch.where(mask[idx])[1].max()) + 1
        seen += int(mask[idx].sum())
        opt.zero_grad(set_to_none=True)
        _, loss = net(x[idx, :length], y[idx, :length], supervised_only=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i % 8 == 0 or i == steps - 1:
            print(f"Depth update {i + 1}/{steps} loss {loss.item():.5f}", flush=True)
    final = train.validation_loss(net, held, torch.device("cpu"), 8)
    changes = activity(net, probe)
    if any(not torch.isfinite(p).all() for p in net.parameters()) or not all(d > 0 for d in changes):
        raise ValueError("Non-finite weights or inactive block.")
    state = {"warm_start_sha256": before, "seed": 42, "steps": steps, "rate": rate, "batch_size": 8,
             "parent_depth": len(source.blocks), "depth": len(net.blocks), "block_rms": changes,
             "trained_parameters": sum(p.numel() for p in params), "supervised_targets_seen": seen,
             "parameters": sum(p.numel() for p in net.parameters()), "probe_examples": len(valid[::16]),
             "validation_before": initial, "validation_after": final,
             "corpus_sha256": meta["corpus_sha256"], "validation_sha256": meta["validation_sha256"]}
    path = out / "nivo-deep.pt"
    train._publish(path, net, vocab, False, state)
    restored, tokenizer = load_checkpoint(path, "cpu")
    if before != digest(parent) or tokenizer.state() != vocab.state() or len(restored.blocks) != DEPTH:
        raise ValueError("Checkpoint verification failed.")
    with torch.no_grad():
        torch.testing.assert_close(restored(probe)[0], net(probe)[0])
    return {"checkpoint_sha256": digest(path), "training": state}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--learning-rate", type=float, default=0.00002)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = deepen(args.source, args.out, steps=args.steps, rate=args.learning_rate)
    with (args.out / "training.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
