"""Learn a low-rank update for the first token on which two list programs differ."""

from __future__ import annotations

import hashlib

import torch
from torch import Tensor
from torch.nn import functional as F

from medha_local_llm import depth_tune, nivo_numbers, train
from medha_local_llm.nivo_pilot import dialogue, serialize


def programs(validation: bool = False) -> list[train.Conversation]:
    values = (
        nivo_numbers.VALID
        if validation
        else tuple(v for v in nivo_numbers.VALUES if v not in nivo_numbers.ORIGINAL)[::6]
    )
    rows = []
    for n in values:
        for op, item in (("sum", "x"), ("count", "1")):
            for term, short, sign in (("higher", "above", ">"), ("lower", "below", "<")):
                answer = f"def solve(xs):\n    return sum({item} for x in xs if x {sign} {n})\n"
                prompts = (
                    (
                        f"Set the cutoff at {n}. For entries strictly {term} "
                        f"than it, give their {op}. Define solve(xs).",
                        f"Write Python solve(xs). Output the {op} of numbers {short} the limit {n}.",
                    )
                    if validation
                    else (
                        f"The cutoff is {n}. For numbers strictly {term} than "
                        f"it, find the {op}. Code Python solve(xs).",
                        f"With {n} as a threshold, find the {op} of values strictly "
                        f"{term} than it. Write Python solve(xs).",
                        f"Set a limit of {n}. Take entries strictly {term} than "
                        f"it and compute the {op}. Define solve(xs).",
                        f"In Python solve(xs), use {n} as the cutoff and compute the {op} of entries {short} it.",
                        f"Take the cutoff {n}. Find all items {short} it and return their {op}. Give Python solve(xs).",
                        f"Write solve(xs) to get the {op} of all items strictly {term} than {n}. Use Python.",
                        f"For elements {short} {n}, compute the {op}. Implement Python solve(xs).",
                        f"Given {n} as a limit, take items strictly {term} than "
                        f"that limit. Get the {op}. Code solve(xs).",
                    )
                )
                rows.extend(dialogue(prompt, answer) for prompt in prompts)
    return rows


@torch.no_grad()
def features(net, tok, rows: list[train.Conversation]) -> tuple[Tensor, Tensor, Tensor]:
    # Feed the gold prefix only up to the branch point. Never expose the target token.
    prefix = tok.encode("def solve(xs):\n    return sum(")
    prompts = []
    labels = []
    for question, answer in rows:
        ids = tok.encode(answer["content"])
        if ids[: len(prefix)] != prefix:
            raise ValueError("Unexpected token boundary.")
        prompts.append(tok.encode_chat([question], add_assistant_prompt=True) + prefix)
        labels.append(ids[len(prefix)])
    width = max(map(len, prompts))
    if width > net.config.block_size:
        raise ValueError("Program prefix exceeds context.")
    x = torch.tensor([p + [tok.pad_token_id] * (width - len(p)) for p in prompts])
    h = depth_tune.cache_prefix(net, x, len(net.blocks) - 1)
    block = net.blocks[-1]
    h = h + block.attention(block.attention_norm(h))[0]
    h = h[torch.arange(len(rows)), [len(p) - 1 for p in prompts]]
    normalized = block.feed_forward_norm(h)
    ff = block.feed_forward
    u = F.silu(ff.gate_proj(normalized)) * ff.up_proj(normalized)
    return h + ff.down_proj(u), u, torch.tensor(labels)


def fit_lists(net, tok, steps: int = 100) -> dict:
    """Fit only the contrast between alternative continuations, keeping embeddings tied."""
    if steps < 1:
        raise ValueError("Positive step count required.")
    net.eval().requires_grad_(False)
    rows, valid = programs(), programs(True)
    train.check_splits(rows, valid)
    hidden, features_ff, labels = features(net, tok, rows + valid)
    choices, y = torch.unique(labels, return_inverse=True)
    if len(choices) != 2 or len(torch.unique(labels[: len(rows)])) != 2:
        raise ValueError("Expected two possible tokens at the decision point.")
    weights = net.lm_head.weight[choices]
    direction = F.normalize((weights[1] - weights[0]) * net.norm.weight, dim=0)
    delta = torch.zeros(features_ff.size(1), requires_grad=True)
    opt = torch.optim.Adam([delta], lr=0.002)
    size = len(rows)

    def scores(part: slice) -> Tensor:
        update = (features_ff[part] @ delta)[:, None] * direction
        return F.linear(net.norm(hidden[part] + update), weights)

    @torch.no_grad()
    def validation() -> dict:
        logits = scores(slice(size, None))
        margin = (logits[:, 1] - logits[:, 0]) * (2 * y[size:] - 1)
        return {
            "minimum_margin": float(margin.min()),
            "correct": int((margin > 0).sum()),
            "loss": float(F.cross_entropy(logits, y[size:])),
        }

    before = validation()
    for _ in range(steps):
        logits = scores(slice(size))
        margin = (logits[:, 1] - logits[:, 0]) * (2 * y[:size] - 1)
        # Limit both update size and changes to already confident choices.
        loss = F.relu(6 - margin).square().mean() + 0.05 * delta.square().sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([delta], 1.0, error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        net.blocks[-1].feed_forward.down_proj.weight.add_(torch.outer(direction, delta))
    return {
        "examples": size,
        "validation_examples": len(valid),
        "steps": steps,
        "training_sha256": hashlib.sha256(serialize(rows)).hexdigest(),
        "validation_sha256": hashlib.sha256(serialize(valid)).hexdigest(),
        "delta_norm": float(delta.detach().norm()),
        "before": before,
        "after": validation(),
    }
