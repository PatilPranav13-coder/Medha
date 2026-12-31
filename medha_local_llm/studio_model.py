"""Optional CPU sidecar for the frozen Phase 1 checkpoint."""

from __future__ import annotations

import re
from copy import deepcopy
from pathlib import Path

import torch
from torch import Tensor, nn

from .model import MedhaTransformer
from .nivo_transfer import digest
from .studio_image import Landscape

FORMAT = "nivo-studio-v1"
START = 1
END = 2
LIMIT = 166
MODES = ("chat", "code", "image")
PARENT = "77dedf531e63378e0f502e823b0d609c0c4bed23aabb533da0cc9288d306cc12"


def words(text: str) -> list[str]:
    # Normalize simple word forms without depending on a language package.
    lowered = text.casefold().replace("’", "'").replace("i'm", "i am").replace("can't", "cannot")
    return [
        w[:-1] if len(w) > 5 and w.endswith("s") and not w.endswith(("ss", "is", "us")) else w
        for w in re.findall("[a-z]+", lowered)
    ]


# Remove presentation choices from task features. They are bound separately
# at generation time. Programming language must not change the algorithm.
DECORATIONS = {
    "image": set(
        "at sunrise dawn sunset night day daytime daylight moonlit morning noon starry midnight sunset sky please with over under in the an a of wallpaper painting illustration picture landscape draw sketch render illustrate paint create generate make view".split()
    ),
    "code": set(
        "could can you please would write code build implement create give need show me make function python javascript js program in routine a an that to will for".split()
    ),
    "chat": set(),
}


class Reader(nn.Module):
    """Two additional independently trained blocks from the base Transformer."""

    def __init__(self, base: MedhaTransformer, terms: list[str], topics: list[str]):
        super().__init__()
        self.terms = {word: i + 1 for i, word in enumerate(terms)}
        width = base.config.n_embed
        self.tokens = nn.Embedding(len(terms) + 1, width, padding_idx=0)
        self.blocks = deepcopy(base.blocks[-2:])
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(topics)))
        self.register_buffer("domains", torch.tensor([0] + [MODES.index(k.split("/")[0]) + 1 for k in topics[1:]]))

    def ids(self, mode: str, question: str) -> list[int]:
        # Ignore out-of-vocabulary words rather than treating them as evidence.
        return [self.terms["<" + mode + ">"]] + [
            self.terms[w] for w in words(question) if w in self.terms and w not in DECORATIONS[mode]
        ]

    def forward(self, ids: Tensor) -> Tensor:
        x = self.tokens(ids)
        for block in self.blocks:
            x = block(x)[0]
        mask = ids.ne(0).unsqueeze(-1)
        scores = self.output((x * mask).sum(1) / mask.sum(1).sqrt())
        allowed = (self.domains == 0) | (self.domains == ids[:, :1])
        return scores.masked_fill(~allowed, -10000.0)


class Writer(nn.Module):
    """Learn two outputs per topic, selected by language or turn number."""

    def __init__(self, classes: int, pieces: list[str]):
        super().__init__()
        self.pieces = pieces
        self.state = nn.Embedding(2 * classes, 112)
        self.embedding = nn.Embedding(len(pieces), 112, padding_idx=0)
        self.rnn = nn.GRU(112, 112, batch_first=True)
        self.head = nn.Linear(112, len(pieces))

    def forward(self, topic: Tensor, ids: Tensor) -> Tensor:
        initial = self.state(topic)
        h, _ = self.rnn(self.embedding(ids) + initial[:, None, :], initial.unsqueeze(0))
        return self.head(h)

    @torch.inference_mode()
    def decode(self, topic: int, variant: int) -> str | None:
        code = self.state.weight[2 * topic + variant].view(1, 1, -1)
        h = code
        token = torch.tensor([[START]])
        result = []
        for _ in range(LIMIT):
            _, h = self.rnn(self.embedding(token) + code, h)
            prob, token = self.head(h[0]).softmax(-1).max(-1, keepdim=True)
            index = int(token.item())
            if float(prob.item()) < 0.80 or index < END:
                return None
            if index == END:
                return "".join(result) or None
            result.append(self.pieces[index])
        return None


class Studio(nn.Module):
    def __init__(self, base: MedhaTransformer, terms: list[str], pieces: list[str], topics: list[str]):
        super().__init__()
        self.topics = topics
        self.reader = Reader(base, terms, topics)
        self.writer = Writer(len(topics), pieces)
        self.art = Landscape()

    @torch.inference_mode()
    def predict(self, mode: str, prompt: str) -> int:
        ids = self.reader.ids(mode, prompt)
        if not 2 <= len(ids) <= 48:
            return 0
        p, index = self.reader(torch.tensor([ids])).softmax(-1)[0].max(0)
        topic = int(index)
        if float(p) < 0.93 or not self.topics[topic].startswith(mode + "/"):
            return 0
        return topic


def load_studio(path: Path, base_path: Path, base: MedhaTransformer) -> Studio:
    if digest(base_path) != PARENT:
        raise ValueError("The studio requires the matching Phase 1 checkpoint.")
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or data.get("format") != FORMAT or data.get("parent") != PARENT:
        raise ValueError("Incompatible studio checkpoint.")
    for field, limit in (("terms", 4096), ("pieces", 2048), ("topics", 128)):
        items = data.get(field)
        if (
            not isinstance(items, list)
            or not 1 <= len(items) <= limit
            or any(not isinstance(item, str) or len(item) > 96 for item in items)
        ):
            raise ValueError("Invalid studio vocabulary.")
    model = Studio(base, data["terms"], data["pieces"], data["topics"]).cpu()
    model.load_state_dict(data["state"], strict=True)
    if any(not torch.isfinite(v).all() for v in model.parameters()):
        raise ValueError("Non-finite studio weights.")
    return model.eval().requires_grad_(False)
