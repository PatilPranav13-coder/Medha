"""Train and evaluate flowchart symbol recognition and generation offline."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from .symbols import LABELS, SIZE, VERSION, Symbols, grid, load


def reference(points: Tensor, labels: Tensor) -> Tensor:
    """Original synthetic geometry. Kept out of the inference module."""
    x, y = points.unbind(-1)
    a, b = x.abs(), y.abs()
    return torch.stack((
        torch.maximum(a - .76, b - .50),
        (a + b - .83) * .7071,
        (x.square() + y.square()).sqrt() - .66,
        ((a - .36).relu().square() + y.square()).sqrt() - .43,
        torch.maximum((x + .4*y).abs() - .58, b - .54),
        torch.maximum(-y - .6, (.87 * a + .5*y - .37)),
    ), -1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)


def images(n: int, rng: torch.Generator, *, shift: float = .09) -> tuple[Tensor, Tensor]:
    def rand(*dims: int):
        return torch.rand(n, *dims, generator=rng)

    labels = torch.arange(n) % (len(LABELS)+1)
    points = (grid(SIZE) - (2*rand(1, 1, 2)-1)*shift) / (.84 + .22*rand(1, 1, 1))
    classes = labels[:, None, None].expand(-1, SIZE, SIZE)
    d = reference(points, classes.clamp_max(len(LABELS)-1))
    ink = (.5 + (.025 + .05*rand(1, 1) - d.abs()) * 16).clamp(0, 1)
    noise = (rand(SIZE, SIZE) > .88).float()
    ink = torch.where(classes == len(LABELS), noise, ink)
    return (ink * (.62 + .38*rand(1, 1)) + .08*rand(SIZE, SIZE)).unsqueeze(1), labels


def distractors(n: int, rng: torch.Generator) -> Tensor:
    """Include filled silhouettes and stray strokes in the rejection class."""
    points = (grid(SIZE) - (torch.rand(n, 1, 1, 2, generator=rng) - .5) * .24)
    scale = .46 + .5 * torch.rand(n, 1, 1, generator=rng)
    points = points / scale.unsqueeze(-1)
    labels = torch.arange(n) % (len(LABELS) + 2)
    d = reference(points, labels[:, None, None].expand(-1, SIZE, SIZE).clamp_max(len(LABELS)-1))
    x, y = points.unbind(-1)
    mask = torch.where(labels[:, None, None] < len(LABELS), d <= 0, (x-y).abs() < .1)
    mask |= (labels[:, None, None] == len(LABELS)+1) & ((x+y).abs() < .1)
    return mask.float().unsqueeze(1)


def classify(net: Symbols, x: Tensor) -> list[str | None]:
    # Exercise the byte quantization, contrast and confidence gates used by the API.
    pixels = ((1-x.clamp(0, 1))*255).round().byte().flatten(1).tolist()
    return [net.recognize(bytes(row)) for row in pixels]


@torch.inference_mode()
def measure(net: Symbols) -> dict:
    def score(shift: float) -> dict:
        x, _ = images(700, torch.Generator().manual_seed(991), shift=shift)
        results = classify(net, x)
        classes = (*LABELS, None)
        return {label or "noise": results[i::len(classes)].count(label) for i, label in enumerate(classes)}

    records = score(.12)
    shifted = score(.34)
    negative = distractors(160, torch.Generator().manual_seed(551))
    rejected = classify(net, negative).count(None)
    overlaps, roundtrips = [], 0
    for i, name in enumerate(LABELS):
        d = reference(grid(128), torch.full((128, 128), i))
        for stroke in (2, 4, 6):
            ink = net.draw(name, stroke)
            truth = d.abs() * 64 <= stroke / 2
            mask = ink >= .5
            overlaps.append(float((mask & truth).sum() / (mask | truth).sum()))
            small = F.avg_pool2d(ink[None, None], 4)
            crop = bytes((255 - small * 222).round().byte().flatten().tolist())
            roundtrips += int(net.recognize(crop) == name)
    return {"correct_per_100": records, "shifted_per_100": shifted,
            "distractors_rejected_of_160": rejected, "outline_iou_mean": sum(overlaps)/len(overlaps),
            "outline_iou_min": min(overlaps), "recognized_renders_of_18": roundtrips}


def train(out: Path, steps: int = 1800) -> dict:
    if not 1 <= steps <= 5000:
        raise ValueError("Expected 1 to 5000 steps.")
    out.mkdir(parents=True, exist_ok=False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        rng = torch.Generator().manual_seed(788)
        net = Symbols()
        before = measure(net)
        opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.001)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0001)
        for step in range(steps):
            coords = torch.rand(2048, 2, generator=rng) * 2 - 1
            labels = torch.randint(len(LABELS), (2048,), generator=rng)
            target = reference(coords, labels)
            loss = (net.distance(coords, labels) - target).abs().mean()
            if step % 3 == 0:
                x, y = images(56, rng, shift=.30 if step % 2 else .14)
                x = torch.cat((x, distractors(8, rng)))
                y = torch.cat((y, torch.full((8,), len(LABELS))))
                loss = loss + F.cross_entropy(net.classifier(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            schedule.step()
    path = out / "symbols.pt"
    torch.save({"version": VERSION, "model": net.state_dict(), "labels": LABELS}, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    restored = load(path, digest)
    report = {"version": VERSION, "steps": steps, "sha256": digest,
              "parameters": sum(p.numel() for p in net.parameters()), "before": before,
              "after": measure(restored), "scope": "synthetic flowchart outlines, single crops"}
    for label in LABELS:
        (out / (label + ".png")).write_bytes(restored.png(label))
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1800)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(train(args.out, args.steps)))
