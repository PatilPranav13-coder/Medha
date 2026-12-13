"""Continue a verified Medha v1 planner checkpoint and run a matched attention experiment."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from .web_context import CONTEXT_FORMAT, ContextTagger, grams
from .web_curriculum import curriculum, protected_words
from .web_requirements import TAGS, WebRequirements


@dataclass(frozen=True)
class Recipe:
    steps: int = 2400
    seed: int = 2911
    batch_size: int = 32
    learning_rate: float = 0.0015
    data_seed: int = 902
    masking: str = "preserve-cues-v1"


Rows = list[tuple[list[str], list[int]]]


def tensors(rows: Rows, lexicon: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    width = max(len(x) for x, _ in rows)
    lookup = {w: i for i, w in enumerate(lexicon, 1)}
    x = torch.tensor([[lookup[w] for w in parts] + [0] * (width - len(parts)) for parts, _ in rows])
    labels = torch.tensor([y + [-100] * (width - len(y)) for _, y in rows])
    subwords = torch.tensor([grams(w) for w in ["", *lexicon]])
    return x, labels, subwords


def fit(parent: WebRequirements, rows: Rows, out: Path, bidirectional: bool, recipe: Recipe) -> dict:
    if type(parent) is not WebRequirements:
        raise ValueError("Continuation requires a v1 pilot.")
    if recipe.masking != "preserve-cues-v1":
        raise ValueError("Unknown augmentation policy.")
    if not 1 <= recipe.steps <= 5000:
        raise ValueError("Use 1 to 5000 steps.")
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(recipe.seed)
    lexicon = sorted({word for parts, _ in rows for word in parts} | set(parent.lexicon))
    x, labels, subwords = tensors(rows, lexicon)
    model = ContextTagger(len(lexicon) + 1, bidirectional)
    model.initialize(parent, lexicon)
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe.learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, recipe.steps, eta_min=0.00015)
    weights = labels[labels >= 0].bincount(minlength=len(TAGS)).clamp_min(1).float().rsqrt()
    # Draw all indices before training so both attention modes see identical minibatches.
    batches = torch.randint(len(rows), (recipe.steps, recipe.batch_size))
    # A zero tag is not proof of irrelevance. Hiding words like "skip"
    # and "keep" can make opposite requests identical with conflicting labels.
    unknown = len(lexicon) + 1
    subwords = torch.cat([subwords, torch.zeros_like(subwords[:1])])
    protected = protected_words()
    replaceable = torch.tensor([False] + [word not in protected for word in lexicon])[x] & labels.eq(0)
    losses = []
    for step, indices in enumerate(batches, start=1):
        ids = x[indices]
        width = int(ids.ne(0).sum(dim=1).max())
        ids = ids[:, :width]
        mask = replaceable[indices, :width] & (torch.rand(ids.shape) < 0.1)
        ids = ids.masked_fill(mask, unknown)
        optimizer.zero_grad(set_to_none=True)
        logits = model(ids, ids.ne(0), subwords)
        loss = nn.functional.cross_entropy(logits.transpose(1, 2), labels[indices, :width], weight=weights)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        losses.append(float(loss.detach()))
        if step % 400 == 0:
            print("step", step, "mean loss", sum(losses[-100:]) / 100, flush=True)
    metadata = {
        "format": CONTEXT_FORMAT,
        "bidirectional": bidirectional,
        "parent_sha256": parent.digest,
        "production_promotion_eligible": False,
        "torch_version": str(torch.__version__),
        "recipe": asdict(recipe),
        "training_briefs": len(rows),
        "parameters": sum(p.numel() for p in model.parameters()),
        "training_sha256": hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
        "batch_order_sha256": hashlib.sha256(json.dumps(batches.tolist()).encode()).hexdigest(),
        "initial_mean_loss": sum(losses[:100]) / len(losses[:100]),
        "final_mean_loss": sum(losses[-100:]) / len(losses[-100:]),
    }
    path = out / "web-requirements.pt"
    torch.save({**metadata, "model": model.state_dict(), "lexicon": lexicon, "tags": TAGS}, path)
    metadata["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "training.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def run(base: Path, sha256: str, out: Path, bidirectional: bool) -> None:
    torch.set_num_threads(1)
    parent = WebRequirements.load(base, sha256)
    recipe = Recipe()
    rows = curriculum(recipe.data_seed)
    result = fit(parent, rows, out, bidirectional, recipe)
    print("SHA-256", result["checkpoint_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--causal-control", action="store_true")
    args = parser.parse_args()
    run(args.base, args.sha256, args.out, not args.causal_control)
