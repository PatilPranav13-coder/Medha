"""Local single-symbol vision experiment for the project library.

The recognizer reads one 32x32 luminance crop. A separate neural field
predicts the signed distance to an outline at any normalized pixel.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
import struct
import zlib

import torch
from torch import Tensor, nn
from torch.nn import functional as F

LABELS = ("process", "decision", "connector", "terminal", "data", "merge")
SIZE = 32
VERSION = "flow-symbols-v1"


def grid(size: int) -> Tensor:
    v = (torch.arange(size) + .5) * (2 / size) - 1
    yy, xx = torch.meshgrid(v, v, indexing="ij")
    return torch.stack((xx, yy), -1)


class Symbols(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Conv2d(1, 12, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(12, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 32, 3, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(32 * 8 * 8, 48), nn.ReLU(), nn.Linear(48, len(LABELS) + 1))
        self.decoder = nn.Sequential(nn.Linear(len(LABELS) + 2, 64), nn.ReLU(),
                                     nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(),
                                     nn.Linear(32, 1))

    def distance(self, coords: Tensor, labels: Tensor) -> Tensor:
        features = torch.cat((coords, F.one_hot(labels, len(LABELS)).float()), -1)
        return self.decoder(features).squeeze(-1)

    @torch.inference_mode()
    def recognize(self, pixels: bytes) -> str | None:
        if len(pixels) != SIZE * SIZE:
            raise ValueError("Expected a single 32 by 32 grayscale crop.")
        x = torch.tensor(list(pixels), dtype=torch.float32).view(1, 1, SIZE, SIZE)
        if float(x.max() - x.min()) < 64:
            return None
        ink = 1 - x / 255
        if not .015 <= float(ink.mean()) <= .38:
            return None
        score, label = self.classifier(ink).softmax(-1)[0].max(0)
        return LABELS[int(label)] if score >= .9 and label < len(LABELS) else None

    @torch.inference_mode()
    def draw(self, name: str, stroke: int) -> Tensor:
        if name not in LABELS or type(stroke) is not int or not 2 <= stroke <= 6:
            raise ValueError("Unsupported symbol or stroke.")
        labels = torch.full((128, 128), LABELS.index(name))
        distance = self.distance(grid(128), labels)
        return (.5 + stroke / 2 - distance.abs() * 64).clamp(0, 1)

    def png(self, name: str, stroke: int = 4) -> bytes:
        ink = self.draw(name, stroke)
        rows = (255 - 222 * ink).round().byte().tolist()
        raw = b"".join(b"\0" + bytes(row) for row in rows)

        def chunk(kind: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

        header = struct.pack(">IIBBBBB", 128, 128, 8, 0, 0, 0, 0)
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def load(path: Path, expected_sha256: str) -> Symbols:
    with path.open("rb") as f:
        raw = f.read(1_000_001)
    if len(raw) > 1_000_000 or hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Symbol checkpoint integrity check failed.")
    data = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    if data.get("version") != VERSION or data.get("labels") != LABELS:
        raise ValueError("Unsupported symbol checkpoint.")
    model = Symbols()
    model.load_state_dict(data["model"], strict=True)
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite symbol parameters.")
    return model.eval()
