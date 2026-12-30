"""CPU language-model fine tuning of the last two Transformer blocks with rehearsal."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from medha_local_llm import depth_tune, train
from medha_local_llm.conversation_data import DATA
from medha_local_llm.conversation_pointer import ConversationPointer
from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_pilot import dialogue, serialize
from medha_local_llm.nivo_transfer import digest


def examples(split: str) -> dict[str, list[train.Conversation]]:
    """Separate the speakers and properties. Reserve one prompt per response for testing."""
    if split not in ("train", "validation", "test"):
        raise ValueError(split)
    index = ("train", "validation", "test").index(split)
    names = (
        "Leo Kay Sami Rey Gia Ken Ian Liv Omar Rose Noor Jo Eden Mia Lin Uma",
        "Vin Hana Alec Tara",
        "Bess Ron Zak Vina",
    )[index].split()
    traits = ("tired late safe busy ready awake calm cold", "early shy", "quiet hungry")[index].split()
    facts = []
    for i, name in enumerate(names):
        other = names[(i + 1) % len(names)]
        for trait in traits:
            # The same question appears with all three answers. A new name
            # is unknown and a negation is evidence against the statement.
            for subject, negation, answer in ((name, "", "Yes"), (name, "not ", "No"), (other, "", "Unknown")):
                q = f"{subject} is {negation}{trait}. Is {name} {trait}?"
                facts.append(dialogue(q, answer))
    social = []
    for family in DATA:
        for answer, phrases in family:
            prompts = phrases.split("|")
            selected = prompts[:-2] if not index else [prompts[-index]]
            social.extend(dialogue(q, answer) for q in selected)
    return {"evidence": facts, "social": social}


def rows(groups):
    return [r for batch in groups.values() for r in batch]


def signature(data) -> str:
    return hashlib.sha256(serialize(data)).hexdigest()


def cache(net, tok, items, start):
    x, y, mask = train.chat_batch(tok, items, net.config.block_size)
    return depth_tune.cache_prefix(net, x, start), y, mask


def projection(net, hidden, mask, start):
    for layer in net.blocks[start:]:
        hidden, _ = layer(hidden)
    return net.lm_head(net.norm(hidden[mask]))


@torch.no_grad()
def metrics(net, batch, start):
    total = count = loss = 0
    hidden, y, mask = batch
    for i in range(0, len(y), 16):
        s = slice(i, i + 16)
        scores = projection(net, hidden[s], mask[s], start)
        labels = y[s][mask[s]]
        loss += float(F.cross_entropy(scores, labels, reduction="sum"))
        count += int((scores.argmax(-1) == labels).sum())
        total += len(labels)
    return {"tokens": total, "correct": count, "loss": loss / total}


def adapt(net, tok, data, dev, replay, steps, rate):
    if steps < 1 or not 0 < rate < 1 or len(net.blocks) < 2:
        raise ValueError("Need two blocks, a positive step count and a rate between zero and one.")
    train.check_splits(data, dev)
    train.check_splits(replay, dev)
    start = len(net.blocks) - 2
    net.eval().requires_grad_(False)
    tail = net.blocks[start:]
    tail.requires_grad_(True)
    optimizer = torch.optim.AdamW(tail.parameters(), lr=rate, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=rate / 15)
    hidden, y, mask = cache(net, tok, data, start)
    valid = cache(net, tok, dev, start)
    anchor, _, anchor_mask = cache(net, tok, replay, start)
    # Rehearse the frozen parent's predictions on earlier training examples.
    # Keep only supervised hidden states, avoiding a large cached vocab tensor.
    with torch.no_grad():
        reference = anchor
        for block in tail:
            reference = block(reference)[0]
    before = metrics(net, valid, start)
    history = []
    best = None
    best_loss = before["loss"]
    for step in range(1, steps + 1):
        idx = torch.randint(len(y), (20,))
        logits = projection(net, hidden[idx], mask[idx], start)
        loss = F.cross_entropy(logits, y[idx][mask[idx]])
        keep = torch.randint(len(anchor), (10,))
        m = anchor_mask[keep]
        predicted = projection(net, anchor[keep], m, start)
        baseline = net.lm_head(net.norm(reference[keep][m]))
        preserve = F.kl_div(F.log_softmax(predicted, dim=-1), F.softmax(baseline, dim=-1), reduction="batchmean")
        optimizer.zero_grad(set_to_none=True)
        (loss + 3 * preserve).backward()
        torch.nn.utils.clip_grad_norm_(tail.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step % 50 == 0 or step == steps:
            score = metrics(net, valid, start)
            history.append({"step": step, **score})
            if score["loss"] < best_loss:
                best_loss = score["loss"]
                best = (step, {k: v.clone() for k, v in tail.state_dict().items()})
    if best is None:
        raise RuntimeError("No validation improvement. Source retained.")
    tail.load_state_dict(best[1])
    return {
        "before": before,
        "validation": history,
        "selected_step": best[0],
        "trained_parameters": sum(p.numel() for p in tail.parameters()),
    }


def tune(source: Path, out: Path, steps: int = 350, rate: float = 0.0006) -> dict:
    if out.exists() or source.resolve() == out.resolve():
        raise FileExistsError(out)
    base = digest(source)
    net, tok = load_checkpoint(source, "cpu")
    if net.retained is not None or len(net.blocks) != 100 or type(net.word_pointer) is not ConversationPointer:
        raise ValueError("Use the 100-layer v6 checkpoint.")
    before = {k: v.clone() for k, v in net.state_dict().items()}
    data, dev, test = [rows(examples(s)) for s in ("train", "validation", "test")]
    replay = random.Random(260).sample(depth_tune.practice(), 256)
    train.check_splits(data + dev + replay, test)
    torch.manual_seed(260)
    report = adapt(net, tok, data, dev, replay, steps, rate)
    state = net.state_dict()
    changed = {k: float((v - before[k]).norm()) for k, v in state.items() if not torch.equal(v, before[k])}
    if not changed or any(not k.startswith(("blocks.98.", "blocks.99.")) for k in changed):
        raise RuntimeError("Unexpected parameter update.")
    if any(not p.isfinite().all() for p in net.parameters()) or digest(source) != base:
        raise RuntimeError("Invalid weights or modified parent.")
    report.update(
        parent_sha256=base,
        seed=260,
        steps=steps,
        rate=rate,
        update_norms=changed,
        data={
            k: {"count": len(r), "sha256": signature(r)}
            for k, r in (("train", data), ("validation", dev), ("test", test), ("replay", replay))
        },
    )
    train._publish(out, net, tok, False, report)
    restored, other = load_checkpoint(out, "cpu")
    if other.state() != tok.state() or any(not torch.equal(state[k], v) for k, v in restored.state_dict().items()):
        raise RuntimeError("Reload verification failed.")
    return {"training": report, "sha256": digest(out)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--rate", type=float, default=0.0006)
    options = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(tune(options.source, options.out, options.steps, options.rate), indent=2))
