"""CPU training and paired evaluation of a Medha language adapter.

Features before and after the final MLP are fixed under this particular update.
Caching them once is algebraically equivalent to running the frozen layers on
each optimizer step. Only answer positions, including the stop token, are scored.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
import time

import torch
from torch import Tensor
from torch.nn import functional as F

from .language_adapter import LowRank, make_adapter, merge, read_adapter, save_adapter
from .language_data import Example, examples
from .model import MedhaTransformer
from .qwen import BASE, REVISION, QwenCodec, load_base

SEED = 7483


@dataclass
class Features:
    inputs: Tensor
    residual: Tensor
    targets: Tensor


@torch.no_grad()
def features(net: MedhaTransformer, codec: QwenCodec, tasks: list[Example]) -> Features:
    """No labels in the prefix. Padding is to the right of every valid token."""
    rows = []
    for task in tasks:
        prefix = codec.encode_chat(task.messages(), add_assistant_prompt=True)
        target = codec.encode(task.answer) + [codec.eos_token_id]
        if len(prefix) + len(target) > net.config.block_size:
            raise ValueError("Example exceeds model context.")
        rows.append((prefix + target[:-1], [-100] * (len(prefix)-1) + target))
    rows.sort(key=lambda row: len(row[0]))
    inputs, residuals, targets = [], [], []
    for start in range(0, len(rows), 8):
        batch = rows[start:start+8]
        width = len(batch[-1][0])
        x = torch.tensor([r + [0]*(width-len(r)) for r, _ in batch])
        y = torch.tensor([a + [-100]*(width-len(a)) for _, a in batch])
        state = net.token_embedding(x)
        for block in net.blocks[:-1]:
            state, _ = block(state)
        last = net.blocks[-1]
        attention, _ = last.attention(last.attention_norm(state))
        residual = (state + attention)[y != -100]
        normed = last.feed_forward_norm(residual)
        ff = last.feed_forward
        u = F.silu(ff.gate_proj(normed)) * ff.up_proj(normed)
        inputs.append(u)
        residuals.append(residual + ff.down_proj(u))
        targets.append(y[y != -100])
    return Features(torch.cat(inputs), torch.cat(residuals), torch.cat(targets))


def loss(net: MedhaTransformer, adapter: LowRank, data: Features, indices: Tensor) -> Tensor:
    state = data.residual[indices] + adapter(data.inputs[indices])
    return F.cross_entropy(net.lm_head(net.norm(state)), data.targets[indices])


@torch.no_grad()
def nll(net: MedhaTransformer, adapter: LowRank, data: Features) -> float:
    chunks = torch.arange(len(data.targets)).split(64)
    return sum(loss(net, adapter, data, i).item() * len(i) for i in chunks) / len(data.targets)


def fit(net: MedhaTransformer, adapter: LowRank, train: Features, dev: Features,
        steps: int, lr: float) -> list[dict]:
    if any(p.requires_grad for p in net.parameters()) or net.training:
        raise ValueError("The backbone must be frozen and in evaluation mode.")
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr/10)
    rng = torch.Generator().manual_seed(SEED)
    best, best_loss, curve = None, float("inf"), []
    for step in range(steps+1):
        if step:
            indices = torch.randint(len(train.targets), (32,), generator=rng)
            opt.zero_grad(set_to_none=True)
            objective = loss(net, adapter, train, indices)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
        if step % max(1, steps//4) == 0 or step == steps:
            value = nll(net, adapter, dev)
            curve.append({"step": step, "dev_nll": value})
            print("Step", step, "development loss", round(value, 5), flush=True)
            if value < best_loss:
                best, best_loss = copy.deepcopy(adapter.state_dict()), value
    if best is None or best_loss >= curve[0]["dev_nll"]:
        raise RuntimeError("No improvement over the base on development data. No adapter exported.")
    adapter.load_state_dict(best)
    return curve


@torch.inference_mode()
def evaluate(net: MedhaTransformer, codec: QwenCodec, tasks: list[Example]) -> dict:
    """Every prompt generates its own answer. The code task is strict text match."""
    groups = {}
    for task in tasks:
        ids = codec.encode_chat(task.messages(), add_assistant_prompt=True)
        if len(ids) + 48 > net.config.block_size:
            raise ValueError("Evaluation would drop the conversation history.")
        groups.setdefault(len(ids), []).append((task, ids))
    results = {}
    for width, rows in sorted(groups.items()):
        tokens = torch.tensor([ids for _, ids in rows])
        outputs = net.generate(tokens, 48, temperature=1., top_p=1., top_k=1, eos_token_id=codec.eos_token_id)
        for (task, _), answer in zip(rows, outputs[:, width:].tolist(), strict=True):
            row = results.setdefault(task.skill, {"exact": 0, "total": 0, "truncated": 0})
            row["total"] += 1
            if codec.eos_token_id not in answer:
                row["truncated"] += 1
                continue
            reply = codec.decode(answer[:answer.index(codec.eos_token_id)]).strip()
            row["exact"] += int(reply == task.answer)
    return results


def train(directory: Path, out: Path, steps: int = 320, lr: float = .003, curriculum: int = 2) -> dict:
    if not 1 <= steps <= 2000 or not 0 < lr <= .05:
        raise ValueError("Invalid step count or learning rate.")
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    net, codec = load_base(directory)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        adapter = make_adapter(net)
    splits = {key: examples(key, curriculum) for key in ("train", "dev", "test")}
    identities = [set(i.key for i in rows) for rows in splits.values()]
    if len(set.union(*identities)) != sum(map(len, identities)):
        raise ValueError("Data identities overlap.")
    print("Preparing frozen features", flush=True)
    training = features(net, codec, splits["train"])
    dev = features(net, codec, splits["dev"])
    print("Supervised target tokens", len(training.targets), flush=True)
    curve = fit(net, adapter, training, dev, steps, lr)
    # Read the held-out answers only after checkpoint selection.
    path = out / "medha-language.pt"
    digest = save_adapter(path, adapter)
    restored = read_adapter(path, net, digest)
    held = features(net, codec, splits["test"])
    initial = make_adapter(net)
    losses = {"before": nll(net, initial, held), "after": nll(net, restored, held)}
    print("Held-out answer loss", losses, flush=True)
    before = evaluate(net, codec, splits["test"])
    print("Unmodified base", before, flush=True)
    merge(net, restored)
    after = evaluate(net, codec, splits["test"])
    print("With adapter", after, flush=True)
    report = {
        "base": BASE, "revision": REVISION, "base_parameters": sum(p.numel() for p in net.parameters()),
        "trainable_parameters": sum(p.numel() for p in adapter.parameters()),
        "adapter_sha256": digest, "torch": str(torch.__version__), "device": "cpu", "seed": SEED,
        "curriculum": curriculum, "steps": steps, "learning_rate": lr, "curve": curve, "selected_step": min(curve, key=lambda v: v["dev_nll"])["step"],
        "target_tokens": len(training.targets), "counts": {k: len(v) for k, v in splits.items()},
        "split_sha256": {k: hashlib.sha256(json.dumps([asdict(row) for row in v]).encode()).hexdigest()
                         for k, v in splits.items()},
        "test_nll": losses, "before": before, "after": after, "production_promotion_eligible": False,
        "seconds": round(time.monotonic() - started, 2),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--curriculum", type=int, choices=(1, 2), default=2)
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--lr", type=float, default=.003)
    args = parser.parse_args()
    train(args.base, args.out, args.steps, args.lr, args.curriculum)
