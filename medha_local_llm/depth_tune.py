"""Tune the final blocks of an expanded checkpoint with the fixed prefix computed once."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from medha_local_llm import instruction_data as old, nivo_numbers as prior, recall_data, remember, train
from medha_local_llm.deepen import DEPTH, activity
from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_pilot import dialogue, serialize
from medha_local_llm.nivo_transfer import digest


def practice() -> list[train.Conversation]:
    rows = []
    values = [a for a in prior.VALUES if a not in prior.ORIGINAL][::6]
    for a in values:
        for sign, term in (("<", "under"), (">", "over")):
            for op, expr in (("count", "1"), ("sum", "x")):
                answer = f"def solve(xs):\n    return sum({expr} for x in xs if x {sign} {a})\n"
                for prompt in (
                    f"Python function solve(xs) please. Select entries strictly {term} {a}. Return their {op}.",
                    f"Python method solve(xs) needed. Keep inputs strictly {term} {a}. Compute the {op}.",
                    f"Define solve(xs) in Python. Only use items {term} {a}. Return their {op}.",
                    f"Code solve(xs) in Python. Only use numbers strictly {term} {a}. Output their {op}.",
                    f"Python function requested. Use solve(xs) for items {term} {a}. Find their {op}.",
                ):
                    rows.append(dialogue(prompt, answer))
    # Refresh conversational openings and corrections along with the comparator.
    for slot, choices in old.SLOTS.items():
        for i, a in enumerate(choices):
            b = choices[(i+2) % len(choices)]
            for start, change in ((f"I selected {a} for my {slot}.", f"Make it {b} instead."),
                                  (f"I picked {a} for the {slot}.", f"Switch to {b}.")):
                rows.append(dialogue(start, "Understood."))
                rows.append(dialogue(start, "Understood.", change, "Updated."))
    for a, b in prior.cycle(tuple(values)):
        for start in (f"The voltage reads {a} V.", f"The meter says {a} V."):
            rows.append(dialogue(start, "Understood."))
            rows.append(dialogue(start, "Understood.", f"Correction, the reading is {b} V.", "Updated."))
    for group in remember.conversations("train").values():
        rows.extend(row[:end] for row in group[::29] for end in (2, 4))
    rows.extend(r for group in remember.tutoring("train").values() for r in group[::4])
    for group in old.coding(tuple(values), "train").values():
        rows.extend(group[::max(len(group)//48, 1)])
    rows.extend(old.chat_variants()[::2])
    return train.distinct_chats(rows)


@torch.no_grad()
def cache_prefix(net, x: torch.Tensor, start: int, batch: int = 32) -> torch.Tensor:
    """Compute causal features with dropout off. No token from another row is visible."""
    net.eval()
    outputs = []
    for ids in x.split(batch):
        hidden = net.token_embedding(ids)
        for block in net.blocks[:start]:
            hidden, _ = block(hidden)
        outputs.append(hidden)
    return torch.cat(outputs)


def tune(source: Path, out: Path, valid_path: Path, steps: int = 128, rate: float = 0.00024) -> dict:
    if steps < 1 or not 0 < rate < 1:
        raise ValueError("Positive update count and a learning rate below one required.")
    before = digest(source)
    net, vocab = load_checkpoint(source, "cpu")
    if len(net.blocks) != DEPTH or net.word_pointer is not None:
        raise ValueError("Use a bare expanded decoder.")
    meta = torch.load(source, map_location="cpu", weights_only=True)["training"]
    valid_bytes = valid_path.read_bytes()
    if hashlib.sha256(valid_bytes).hexdigest() != meta["validation_sha256"]:
        raise ValueError("Wrong validation set.")
    rows = practice()
    valid = train.parse_jsonl(valid_bytes.decode("utf8"))
    recall_data.validate(rows, valid)
    out.mkdir(parents=True, exist_ok=False)
    data = serialize(rows)
    (out / "train.jsonl").write_bytes(data)
    torch.manual_seed(42)
    start = DEPTH - 2
    net.requires_grad_(False)
    net.blocks[start:].requires_grad_(True)
    x, y, mask = train.chat_batch(vocab, rows, net.config.block_size)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=rate/10)
    print(f"Caching first {start} blocks for {len(rows)} training chats.", flush=True)
    cached = cache_prefix(net, x, start)
    for step in range(steps):
        idx = torch.randint(len(rows), (16,))
        opt.zero_grad(set_to_none=True)
        hidden = cached[idx]
        for block in net.blocks[start:]:
            hidden, _ = block(hidden)
        logits = net.lm_head(net.norm(hidden[mask[idx]]))
        loss = F.cross_entropy(logits, y[idx][mask[idx]])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        schedule.step()
    probe = train.chat_batch(vocab, valid[::16], net.config.block_size)
    changes = activity(net, probe[0][:4, :24])
    if any(not torch.isfinite(p).all() for p in net.parameters()) or not all(d > 0 for d in changes):
        raise ValueError("Non-finite weights or inactive block.")
    state = {"warm_start_sha256": before, "seed": 42, "steps": steps, "rate": rate, "batch_size": 16,
             "depth": DEPTH, "frozen_prefix": start, "examples": len(rows), "block_rms": changes,
             "corpus_sha256": hashlib.sha256(data).hexdigest(), "validation_sha256": meta["validation_sha256"],
             "validation_after": train.validation_loss(net, probe, torch.device("cpu"), 8)}
    if digest(source) != before:
        raise ValueError("The source checkpoint changed.")
    path = out / "nivo-tuned.pt"
    train._publish(path, net, vocab, False, state)
    return {"training": state, "checkpoint_sha256": digest(path)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = tune(args.source, args.out, args.validation)
    with (args.out / "training.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
