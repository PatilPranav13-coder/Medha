"""Fine-tune six late blocks with mixed rehearsal and a fixed reference checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from medha_local_llm import train, train_core
from medha_local_llm.conversation_pointer import ConversationPointer
from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_transfer import digest
from medha_local_llm.retain_data import Groups, flatten, practice, scope_data, scope_prompts
from medha_local_llm.retained_tail import DEPTH, RetainedTail, cues
from medha_local_llm.train_recovery import fit


def fit_gate(router: RetainedTail, new, old, *, structure: bool = False) -> dict:
    # Learn word cues first. Then generalize across entities by sharing
    # structural features. Overlapping inputs go to the reference path.
    legacy = {tuple(cues(t["content"], structure=structure)) for row in old for t in row if t["role"] == "user"}
    focus = {tuple(cues(row[-2]["content"], structure=structure)) for row in new}
    if structure:
        focus.update(tuple(cues(text)) for text in scope_prompts())
    focus -= legacy
    pairs = [(list(k), y) for y, group in enumerate((legacy, focus)) for k in sorted(group) if k]
    result = fit(router.gate, pairs, 180 if structure else 350)
    result.update(legacy=len(legacy), focus=len(focus))
    return result


@torch.no_grad()
def old_target(hidden: torch.Tensor, blocks: torch.nn.ModuleList) -> torch.Tensor:
    parts = []
    for part in hidden.split(32):
        for block in blocks:
            part = block(part)[0]
        parts.append(part)
    return torch.cat(parts)


def fit_layers(net, tok, groups: Groups, replay, dev, steps: int, rate: float) -> dict:
    if steps < 1 or not 0 < rate < 1 or net.retained is None:
        raise ValueError("Positive steps, a reference path and a rate below one required.")
    train.check_splits(flatten(groups) + replay, dev)
    net.eval().requires_grad_(False)
    start = len(net.blocks) - DEPTH
    layers = net.blocks[start:]
    layers.requires_grad_(True)
    params = list(layers.parameters())
    opt = torch.optim.AdamW(params, lr=rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=rate / 10)
    order = ["evidence", "social", *(key for key in groups if key not in ("evidence", "social"))]
    if len(order) < 3:
        raise ValueError("Include additional task families.")
    batches = [train_core.cache(net, tok, groups[key], start) for key in order]
    old, y_old, m_old = train_core.cache(net, tok, replay, start)
    target = old_target(old, net.retained.blocks)
    valid = train_core.cache(net, tok, dev, start)
    before = train_core.metrics(net, valid, start)
    best = None
    history = []
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        # Include evidence and social replies in every update. Sample
        # the remaining task families uniformly despite their varying sizes.
        for task, count, weight in ((0, 6, 0.28), (1, 5, 0.30), (int(torch.randint(2, len(batches), ())), 10, 0.42)):
            x, y, m = batches[task]
            idx = torch.randint(len(x), (count,))
            logits = train_core.projection(net, x[idx], m[idx], start)
            loss = F.cross_entropy(logits, y[idx][m[idx]])
            (weight * loss).backward()
        idx = torch.randint(len(old), (6,))
        mask = m_old[idx]
        prediction = train_core.projection(net, old[idx], mask, start)
        expected = net.lm_head(net.norm(target[idx][mask]))
        kl = F.kl_div(prediction.log_softmax(-1), expected.softmax(-1), reduction="batchmean")
        refresh = F.cross_entropy(prediction, y_old[idx][mask])
        (0.85 * kl + 0.15 * refresh).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step % 50 == 0 or step == steps:
            score = train_core.metrics(net, valid, start)
            history.append({"step": step, **score})
            print(f"Step {step}, validation loss {score['loss']:.4f}", file=sys.stderr, flush=True)
            if best is None or score["loss"] < best[0]:
                best = (score["loss"], step, {k: v.clone() for k, v in layers.state_dict().items()})
    if best is None or not best[0] < before["loss"]:
        raise RuntimeError("No improvement on validation. Source retained.")
    layers.load_state_dict(best[2])
    return dict(before=before, validation=history, selected_step=best[1], parameters=sum(p.numel() for p in params))


def validate_parents(net, tok, stable, other) -> tuple[str, ...]:
    for model in (net, stable):
        if (
            len(model.blocks) != 100
            or type(model.word_pointer) is not ConversationPointer
            or model.retained is not None
        ):
            raise ValueError("Use two unrouted 100-layer v6 checkpoints.")
    if tok.state() != other.state() or net.config != stable.config:
        raise ValueError("Checkpoint configurations or tokenizers differ.")
    reference = stable.state_dict()
    names = tuple(f"blocks.{i}." for i in range(len(net.blocks) - DEPTH, len(net.blocks)))
    state = net.state_dict()
    if state.keys() != reference.keys() or any(
        not torch.equal(v, reference[k]) for k, v in state.items() if not k.startswith(names)
    ):
        raise ValueError("Shared weights or readout differ.")
    return names


def tune(source: Path, reference: Path, out: Path, steps: int = 350, rate: float = 0.00027) -> dict:
    if out.exists() or out.resolve() in {source.resolve(), reference.resolve()}:
        raise FileExistsError(out)
    initial = digest(source), digest(reference)
    net, tok = load_checkpoint(source, "cpu")
    stable, other = load_checkpoint(reference, "cpu")
    names = validate_parents(net, tok, stable, other)
    torch.manual_seed(914)
    net.retained = RetainedTail(stable.blocks, tok)
    groups, legacy, dev = practice()
    old = flatten(legacy)
    main = flatten(groups)
    gate = fit_gate(net.retained, main, old)
    print("First routing pass", gate, file=sys.stderr, flush=True)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    report = fit_layers(net, tok, groups, old, dev, steps, rate)
    state = net.state_dict()
    changed = {k: float((v - before[k]).norm()) for k, v in state.items() if not torch.equal(before[k], v)}
    if any(not k.startswith(names) for k in changed) or any(not any(k.startswith(n) for k in changed) for n in names):
        raise RuntimeError("Unexpected parameter updates.")
    torch.manual_seed(915)
    extra = scope_data()
    net.retained.gate.requires_grad_(True)
    routing = fit_gate(net.retained, main, old + extra, structure=True)
    net.retained.eval().requires_grad_(False)
    routing.update(extra=len(extra), seed=915, augmented=len(scope_prompts()))
    if any(not v.isfinite().all() for v in net.state_dict().values()) or (digest(source), digest(reference)) != initial:
        raise RuntimeError("Invalid weights or modified source.")
    report.update(
        parent_sha256=initial[0],
        reference_sha256=initial[1],
        gate=gate,
        routing=routing,
        update_norms=changed,
        seed=914,
        steps=steps,
        rate=rate,
        model_parameters=sum(p.numel() for p in net.parameters()),
        gate_parameters=sum(p.numel() for p in net.retained.gate.parameters()),
        data={
            k: {"count": len(r), "sha256": train_core.signature(r)}
            for k, r in (("train", main), ("validation", dev), ("replay", old), ("scope", extra))
        },
        groups={k: len(v) for k, v in {**groups, **legacy}.items()},
    )
    train._publish(out, net, tok, False, report)
    restored, other = load_checkpoint(out, "cpu")
    if other.state() != tok.state() or any(not torch.equal(state[k], v) for k, v in restored.state_dict().items()):
        raise RuntimeError("Reload verification failed.")
    return {"training": report, "sha256": digest(out)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=350)
    p.add_argument("--rate", type=float, default=0.00027)
    args = p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(tune(args.source, args.reference, args.out, args.steps, args.rate), indent=2))
