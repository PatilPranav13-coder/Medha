"""Procedural training targets for the small neural landscape renderer."""

from __future__ import annotations

import torch
from torch import Tensor

from .studio_image import Landscape


def layers(x: Tensor, y: Tensor, scene: Tensor, shift: Tensor) -> Tensor:
    """Supervise a learned label at each coordinate, with no image files."""
    u = x + shift
    h = y + shift * 0.18
    mountains = torch.zeros_like(x, dtype=torch.long)
    dunes = mountains.clone()
    sea = mountains.clone()
    for i in range(4):
        ridge = 0.46 + 0.086 * i + (0.12 - 0.014 * i) * torch.sin(12 * u + 2.2 * i)
        ridge += 0.036 * torch.sin(24 * u + 2.1 * i) + 0.019 * torch.cos(48 * u + 0.8 * i)
        mountains[h > ridge] = i + 1
        crest = 0.54 + 0.105 * i + 0.081 * torch.sin(5 * u + 1.91 * i) + 0.04 * torch.cos(12 * u + 1.7 * i)
        dunes[h > crest] = i + 1
    mountains[y > 0.72] = 5
    mountains[h > 0.965 + 0.12 * torch.sin(5 * u - 0.9) - 0.02 * torch.sin(24 * u)] = 4
    sea[h > 0.651 + 0.092 * torch.sin(5 * u - 0.65) + 0.016 * torch.cos(24 * u)] = 1
    sea[y > 0.63] = 5
    sea[h > 0.838 + 0.215 * torch.sin(5 * u - 0.48) - 0.019 * torch.sin(24 * u)] = 3
    sea[h > 0.98 + 0.147 * torch.sin(5 * u - 0.96) + 0.012 * torch.sin(48 * u)] = 4
    return torch.where(scene == 0, mountains, torch.where(scene == 1, dunes, sea))


def points(n: int, rng: torch.Generator, validation: bool = False) -> tuple:
    x, y = torch.rand(2, n, generator=rng)
    scene = torch.randint(0, 3, (n,), generator=rng)
    idx = torch.randint(0, 30 if validation else 31, (n,), generator=rng)
    # Non-overlapping composition offsets for training and validation.
    shift = (idx.float() - 15 + 0.5 * validation) * 0.01
    return (x, y, scene, shift), layers(x, y, scene, shift)


def fit_landscape(net: Landscape, steps: int = 1800) -> dict:
    rng = torch.Generator().manual_seed(882)
    opt = torch.optim.AdamW(net.parameters(), lr=0.008)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.001)
    test, y = points(24000, torch.Generator().manual_seed(883), True)

    @torch.no_grad()
    def score():
        pred = net(*test).argmax(-1)
        return [int(((pred == y) & (test[2] == i)).sum()) for i in range(3)]

    result = dict(steps=steps, points_per_step=1536, validation_points=len(y), before=score())
    for _ in range(steps):
        inputs, labels = points(1536, rng)
        loss = torch.nn.functional.cross_entropy(net(*inputs), labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
    net.eval()
    result["after"] = score()
    return result
