"""Choose the decoder update fraction by validation loss, holding the readout fixed."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from medha_local_llm import depth_tune, train, transfer_data
from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_transfer import digest


@torch.inference_mode()
def blend(parent: Path, child: Path, out: Path) -> dict:
    base, t = load_checkpoint(parent, "cpu")
    net, vocab = load_checkpoint(child, "cpu")
    if t.state() != vocab.state() or base.config != net.config or len(net.blocks) != 100:
        raise ValueError("Both 100-layer models must share config and vocabulary.")
    start = len(net.blocks) - 2
    for key in ("token_embedding", "norm", "lm_head"):
        if not torch.equal(getattr(net, key).weight, getattr(base, key).weight):
            raise ValueError("Unexpected changes to the frozen layers.")
    if any(
        not torch.equal(a, b)
        for a, b in zip(base.blocks[:start].parameters(), net.blocks[:start].parameters(), strict=True)
    ):
        raise ValueError("Unexpected changes to the frozen layers.")
    _, valid = transfer_data.dialogue_datasets()
    valid.sort(key=lambda row: len(vocab.encode_chat(row)))
    x, y, mask = train.chat_batch(vocab, valid, net.config.block_size)
    validation = []
    for ids, targets, active in zip(x.split(32), y.split(32), mask.split(32), strict=True):
        end = int(torch.where(active)[1].max()) + 1
        validation.append((depth_tune.cache_prefix(net, ids[:, :end], start), active[:, :end], targets[active]))
    params = list(net.blocks[start:].parameters())
    previous = list(base.blocks[start:].parameters())
    updated = [p.clone() for p in params]

    def apply_fraction(fraction: float) -> None:
        for dest, old, new in zip(params, previous, updated, strict=True):
            dest.copy_(torch.lerp(old, new, fraction))

    curve = []
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        apply_fraction(fraction)
        nll = 0.0
        for h, active, labels in validation:
            for layer in net.blocks[start:]:
                h, _ = layer(h)
            nll += float(F.cross_entropy(net.lm_head(net.norm(h[active])), labels, reduction="sum"))
        curve.append({"fraction": fraction, "loss": nll / int(mask.sum())})
    best = min(curve, key=lambda r: r["loss"])["fraction"]
    apply_fraction(best)
    info = {
        "parent_sha256": digest(parent),
        "warm_start_sha256": digest(child),
        "curve": curve,
        "fraction": best,
        "validation_examples": len(valid),
    }
    train._publish(out, net, vocab, False, info)
    return {"training": info, "checkpoint_sha256": digest(out)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("child", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(blend(args.parent, args.child, args.out), indent=2))
