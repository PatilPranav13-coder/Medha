"""Trainable low-rank update for the final SwiGLU down projection."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import torch
from torch import Tensor, nn

from .model import MedhaTransformer
from .qwen import BASE, REVISION, load_base

VERSION = "medha-down-lora-v1"
RANK = 16
MAX_BYTES = 1_000_000


class LowRank(nn.Module):
    def __init__(self, width: int, hidden: int, rank: int = RANK):
        super().__init__()
        self.a = nn.Linear(width, rank, bias=False)
        self.b = nn.Linear(rank, hidden, bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, x: Tensor) -> Tensor:
        return self.b(self.a(x))


def make_adapter(net: MedhaTransformer) -> LowRank:
    layer = net.blocks[-1].feed_forward.down_proj
    return LowRank(layer.in_features, layer.out_features).to(layer.weight.device)


@torch.no_grad()
def merge(net: MedhaTransformer, adapter: LowRank) -> None:
    """Only call on a freshly loaded frozen base. The source file remains unchanged."""
    weight = net.blocks[-1].feed_forward.down_proj.weight
    delta = adapter.b.weight @ adapter.a.weight
    if weight.shape != delta.shape or not torch.isfinite(delta).all():
        raise ValueError("Incompatible or nonfinite language update.")
    weight.add_(delta)


def save_adapter(path: Path, adapter: LowRank) -> str:
    with path.open("xb") as stream:
        torch.save({"format": VERSION, "base": BASE, "revision": REVISION,
                    "state": adapter.state_dict()}, stream)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_adapter(path: Path, net: MedhaTransformer, digest: str) -> LowRank:
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Language adapter integrity check failed.")
    data = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if (not isinstance(data, dict) or data.get("format") != VERSION or
            data.get("base") != BASE or data.get("revision") != REVISION):
        raise ValueError("Language adapter belongs to another model.")
    adapter = make_adapter(net)
    adapter.load_state_dict(data["state"], strict=True)
    if any(not torch.isfinite(value).all() for value in adapter.parameters()):
        raise ValueError("Nonfinite language update.")
    return adapter.eval().requires_grad_(False)


def load_adapted(path: Path, digest: str, device: str | torch.device = "cpu"):
    """An operator installs the pinned base files alongside the small update."""
    net, codec = load_base(path.parent, device)
    merge(net, read_adapter(path, net, digest))
    return net, codec
