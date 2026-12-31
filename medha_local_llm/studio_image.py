"""A small conditional coordinate network for illustrated landscapes. No external assets."""

from __future__ import annotations

import struct
import zlib

import torch
from torch import Tensor, nn

SCENES = ("mountains", "desert", "ocean")
# Zenith, horizon, sun, distant to near silhouettes, and water.
PALETTES = {
    "sunset": "34295f b96a93 ffb67a fff2b3 cf7380 834570 462959 221b40 775285",
    "dawn": "406aaf eca3ae ffe4ad fff5df ca8c9d 786294 3e4569 192b48 7685b2",
    "night": "081535 273775 65abc3 e3faff 386296 194075 122954 08162d 224878",
    "day": "236398 67cbd9 ffe5a7 fff9e1 7cb2ae 38858d 195366 103546 25849c",
}


class Landscape(nn.Module):
    """Predict per-pixel depth layers conditioned on scene and composition."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(15, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 6)
        )

    def forward(self, x: Tensor, y: Tensor, scene: Tensor, shift: Tensor) -> Tensor:
        u = x + shift
        v = y + shift * 0.18
        signals = [x, y, shift, scene == 0, scene == 1, scene == 2]
        for freq in (5, 12, 24, 48):
            signals.extend(((u * freq).sin(), (u * freq).cos()))
        signals.append((v * 67).sin())
        return self.layers(torch.stack(signals, -1))


def palette(name: str) -> Tensor:
    return torch.tensor([list(bytes.fromhex(x)) for x in PALETTES[name].split()], dtype=torch.float32)


def png(rgb: Tensor) -> bytes:
    """Encode an RGB tensor using plain PNG scanlines."""
    height, width, _ = rgb.shape

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    rows = rgb.clamp(0, 255).to(torch.uint8).reshape(height, -1)
    raw = b"".join(b"\0" + bytes(row) for row in rows.tolist())
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


@torch.inference_mode()
def render(net: Landscape, scene: str, style: str, seed: int = 0, width: int = 800) -> bytes:
    if not 64 <= width <= 1024:
        raise ValueError("Unsupported image width.")
    height = 5 * width // 8
    sky, mid, horizon, sun, far, middle, near, front, water = palette(style)
    rng = torch.Generator().manual_seed(seed)
    shift = float(torch.rand((), generator=rng) * 0.30 - 0.15)
    y, x = torch.meshgrid(torch.linspace(0, 1, height), torch.linspace(0, 1, width), indexing="ij")
    layers = []
    for a, b in zip(x.split(24), y.split(24), strict=True):
        logits = net(a, b, torch.full_like(a, SCENES.index(scene)), torch.full_like(a, shift))
        layers.append((logits * 1.9).softmax(-1))
    mask = torch.cat(layers)
    cx = 0.63 - 1.5 * shift
    cy = 0.32 + shift * 0.25
    r = (((x - cx) * 1.6) ** 2 + (y - cy) ** 2).sqrt()

    def plane(a: Tensor) -> Tensor:
        return a.unsqueeze(-1)

    backdrop = torch.lerp(sky, mid, plane((y / 0.38).clamp(0, 1)))
    backdrop = torch.lerp(backdrop, horizon, plane(((y - 0.38) / 0.22).clamp(0, 1)))
    backdrop = torch.lerp(backdrop, sun, plane(0.56 * torch.exp(-6 * r)))
    radius = 0.063 if style == "night" else 0.105
    backdrop = torch.lerp(backdrop, sun, plane(((radius - r) * height + 0.5).clamp(0, 1)))
    if style == "night":
        stars = torch.rand(y.shape, generator=rng)
        backdrop += plane(((stars - 0.999) * 130000).clamp_min(0) * (y < 0.44))
    # Light on water and a little grain give the flat layers depth.
    tide = torch.rand((height, 1), generator=rng)
    streaks = ((110 * x + 12 * tide).sin() + tide * 2 > 1.3).float()
    glint = torch.exp(-(((x - cx) / (0.025 + 0.22 * (y - 0.54).clamp_min(0))) ** 2))
    sea = torch.lerp(water, near, plane(((y - 0.62) * 2.3).clamp(0, 1)))
    sea = torch.lerp(sea, sun, plane((0.16 + 0.68 * streaks) * glint))
    sea += plane(8 * tide + 3 * (110 * y).sin())
    land = mask[..., 1:5] @ torch.stack([far, middle, near, front])
    image = plane(mask[..., 0]) * backdrop + land + plane(mask[..., 5]) * sea
    image += plane(5 * (torch.rand(y.shape, generator=rng) - 0.5))
    return png(image)
