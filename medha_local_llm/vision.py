"""Run a pinned ImageNet ResNet-18 locally on one 224x224 RGB crop.

The browser handles image/video decoding. Neither media URLs nor arbitrary
serialized models are accepted. Only the explicit setup command uses the network.
"""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import torch
from torch.nn import functional as F

SIDE = 224
MODEL = "resnet18-f37072fd.pth"
LABELS = "imagenet_classes.txt"
FILES = {
    MODEL: ("https://download.pytorch.org/models/" + MODEL, 46830571,
            "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"),
    LABELS: ("https://raw.githubusercontent.com/pytorch/hub/c3beaae7d32fca2a23fec30aa7938ef5c9b6e5d5/" + LABELS,
             10472, "1f386e0d1cb6e28b9c2dac651c3dea6801e98ad1b41a14ce6bb1a093d72069f5"),
}


def verified(path: Path) -> bytes:
    _, size, sha = FILES[path.name]
    with path.open("rb") as stream:
        data = stream.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("Vision asset integrity check failed.")
    return data


def setup(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name, (url, size, _) in FILES.items():
        dest = root / name
        if dest.exists():
            verified(dest)
            continue
        with TemporaryDirectory(dir=root) as temp:
            path = Path(temp) / name
            with urlopen(url, timeout=90) as response:
                path.write_bytes(response.read(size + 1))
            verified(path)
            dest.hardlink_to(path)


class Classifier:
    def __init__(self, root: Path):
        self.labels = verified(root / LABELS).decode().splitlines()
        self.state = torch.load(BytesIO(verified(root / MODEL)), map_location="cpu", weights_only=True)
        if len(self.labels) != 1000 or self.state["fc.weight"].shape != (1000, 512):
            raise ValueError("Unexpected vision model.")

    @torch.inference_mode()
    def classify(self, raw: bytes) -> list[dict]:
        if len(raw) != SIDE * SIDE * 3:
            raise ValueError("Expected one 224 × 224 RGB frame.")
        x = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(SIDE, SIDE, 3).float() / 255
        x = (x - torch.tensor([.485, .456, .406])) / torch.tensor([.229, .224, .225])
        x = x.permute(2, 0, 1).unsqueeze(0)
        w = self.state

        def unit(inputs: torch.Tensor, conv: str, norm: str, stride: int) -> torch.Tensor:
            kernel = w[conv + ".weight"]
            y = F.conv2d(inputs, kernel, stride=stride, padding=kernel.shape[-1] // 2)
            return F.batch_norm(y, w[norm + ".running_mean"], w[norm + ".running_var"],
                                w[norm + ".weight"], w[norm + ".bias"], training=False)

        x = F.max_pool2d(F.relu(unit(x, "conv1", "bn1", 2)), 3, stride=2, padding=1)
        for stage in range(1, 5):
            for block in range(2):
                prefix = f"layer{stage}.{block}."
                stride = 2 if stage > 1 and block == 0 else 1
                skip = x if stride == 1 else unit(x, prefix+"downsample.0", prefix+"downsample.1", 2)
                hidden = F.relu(unit(x, prefix+"conv1", prefix+"bn1", stride))
                x = F.relu(skip + unit(hidden, prefix+"conv2", prefix+"bn2", 1))
        logits = F.linear(x.mean((2, 3)), w["fc.weight"], w["fc.bias"])
        values, indices = logits.softmax(dim=1)[0].topk(3)
        return [{"label": self.labels[int(i)], "score": float(v)} for i, v in zip(indices, values, strict=True)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    setup(parser.parse_args().out)
