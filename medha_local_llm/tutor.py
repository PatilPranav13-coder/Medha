"""Continue the published Medha adapter on mixed tasks with a frozen-teacher penalty."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .language_adapter import LowRank, make_adapter, merge, read_adapter, save_adapter
from .language_data import Example
from .model import MedhaTransformer
from .qwen import BASE, REVISION, load_base
from .train_language import Features, evaluate, features, nll

PARENT = "105ef703a0744eea43c3618b449db12709edb1eaff1d06c5ee466f7436bf934c"
SEED = 6147
NAMES = ("amber azure coral dune ember flax granite harbor ink jade kite lake lime moon navy opal "
         "pearl quartz rust stone teal umber velvet wheat zinc violet moss sand cobalt mist gold rose "
         "plum ruby jet orchid ochre sage onyx lotus").split()


def lessons(split: str) -> list[Example]:
    """Each identity belongs to exactly one split. Change the wording again at test time."""
    spans = {"train": range(24), "dev": range(24, 30), "test": range(30, 40)}
    rows = []
    unseen = split == "test"
    for i in spans[split]:
        name = NAMES[i]
        first, second, absent = (f"Meter-{start+i}" for start in (130, 430, 730))
        values = [f"{'-' if i%2 else ''}{11+i}.3 mV", f"{'-' if not i%2 else ''}{82-i}.6 mV"]
        if i % 2:
            values.reverse()
        # Counterfactuals hold context fixed. Changing only the requested ID must change the reply.
        readings = f"[1] {first} measured {values[0]}.\n[2] {second} measured {values[1]}."
        for n, target in enumerate((first, second, absent)):
            ask = (f"Tell me the result for {target}." if unseen else
                   (f"Read {target}." if i % 2 else f"Look up the measurement for {target}."))
            answer = "unknown" if n == 2 else f"{values[n]} [{n+1}]"
            rows.append(Example("missing" if n == 2 else "evidence",
                                (readings + "\n" + ask + " Return only value unit [source number] or unknown if absent.",),
                                answer, name))
        alias = f"{name.title()} {i+51}"
        update = f"{name.title()} {i+91}"
        note = f"Rename the folder to {update}." if i % 2 else f"The spare folder is {update}."
        rows.append(Example("recall", (
            f"I keep my drawings in {alias}.", "Understood.", note, "Thanks for the update.",
            "How should I store backups?", "Keep another copy in a separate location.",
            "Which folder holds my drawings? Just its name." if unseen else "Return only the current drawing folder name."
        ), update if i % 2 else alias, name))
        factor, extra = i % 7 + 2, i + 3
        function = "convert_" + name
        request = (f"Implement {function}(x) in Python. Multiply x by {factor}, then add {extra}."
                   if unseen else f"Write Python function {function}(x) returning {factor} times x plus {extra}.")
        rows.append(Example("code", (request + " Function only, no Markdown.",),
                            f"def {function}(x):\n    return x * {factor} + {extra}", name))
        minutes = i + 2
        rows.append(Example("lesson", (
            (f"Teach a beginner how to turn {minutes} minutes into seconds." if unseen else
             f"Show the conversion of {minutes} minutes to seconds.") +
            " Use one equation and explain the conversion factor in one sentence.",),
            f"{minutes} × 60 = {minutes*60} seconds. Each minute contains 60 seconds.", name))
        rows.append(Example("structured", (
            (f"Encode the item {name} with count {extra}." if unseen else f"Item is {name}. Count is {extra}.") +
            " Return compact JSON only with keys item then count.",),
            json.dumps(dict(item=name, count=extra), separators=(",", ":")), name))
    return rows


def objective(net: MedhaTransformer, adapter: LowRank, data: Features, indices: torch.Tensor) -> torch.Tensor:
    """Keep some probability on the base distribution, including its stop behavior."""
    state = data.residual[indices]
    with torch.no_grad():
        reference = net.lm_head(net.norm(state)).softmax(dim=-1)
    scores = net.lm_head(net.norm(state + adapter(data.inputs[indices])))
    return F.cross_entropy(scores, data.targets[indices]) + 0.4 * F.kl_div(
        scores.log_softmax(dim=-1), reference, reduction="batchmean"
    )


def adapt(net: MedhaTransformer, adapter: LowRank, data: Features, dev: Features,
          steps: int = 240) -> list[dict]:
    if net.training or any(p.requires_grad for p in net.parameters()) or not 1 <= steps <= 1000:
        raise ValueError("Require frozen evaluation backbone and 1 to 1000 updates.")
    # Start at the exact previous checkpoint. Measure it before taking the first step.
    adapter.train().requires_grad_(True)
    rng = torch.Generator().manual_seed(SEED)
    opt = torch.optim.AdamW(adapter.parameters(), lr=0.0015)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00015)
    best, score, curve = None, float("inf"), []
    for step in range(steps + 1):
        if step:
            indices = torch.randint(len(data.targets), (32,), generator=rng)
            opt.zero_grad(set_to_none=True)
            objective(net, adapter, data, indices).backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            decay.step()
        if step % max(1, steps // 4) == 0 or step == steps:
            value = nll(net, adapter, dev)
            print("Development", step, value, flush=True)
            curve.append({"step": step, "nll": value})
            if value < score:
                score, best = value, copy.deepcopy(adapter.state_dict())
    if best is None or score >= curve[0]["nll"]:
        raise RuntimeError("No improvement over parent on development examples.")
    adapter.load_state_dict(best)
    adapter.eval().requires_grad_(False)
    return curve


def train(base: Path, parent: Path, out: Path) -> dict:
    out.mkdir(exist_ok=False, parents=True)
    net, codec = load_base(base)
    prev = read_adapter(parent, net, PARENT)
    current = copy.deepcopy(prev)
    train_rows, dev_rows = lessons("train"), lessons("dev")
    print("Caching frozen states", flush=True)
    data, dev = features(net, codec, train_rows), features(net, codec, dev_rows)
    curve = adapt(net, current, data, dev)
    path = out / "medha-language.pt"
    digest = save_adapter(path, current)
    current = read_adapter(path, net, digest)
    # Hold the tests back until the model has been selected and written.
    test = lessons("test")
    held = features(net, codec, test)
    losses = {key: nll(net, model, held) for key, model in
              (("base", make_adapter(net)), ("parent", prev), ("continued", current))}
    print("Held-out loss", losses, flush=True)
    results = {}
    layer = net.blocks[-1].feed_forward.down_proj
    original = layer.weight.detach().clone()
    for name, model in (("base", None), ("parent", prev), ("continued", current)):
        layer.weight.copy_(original)
        if model is not None:
            merge(net, model)
        results[name] = evaluate(net, codec, test)
        print(name, results[name], flush=True)
    splits = {"train": train_rows, "dev": dev_rows, "test": test}
    report = {
        "base": BASE, "revision": REVISION, "parent_sha256": PARENT, "adapter_sha256": digest,
        "seed": SEED, "torch": str(torch.__version__), "steps": curve[-1]["step"],
        "selected_step": min(curve, key=lambda x: x["nll"])["step"], "curve": curve,
        "trainable_parameters": sum(p.numel() for p in current.parameters()),
        "supervised_tokens": len(data.targets), "test_nll": losses, "exact_match": results,
        "counts": {k: len(v) for k, v in splits.items()},
        "split_sha256": {k: hashlib.sha256(json.dumps([asdict(r) for r in v]).encode()).hexdigest()
                         for k, v in splits.items()},
        "production_promotion_eligible": False,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("--base", "--parent", "--out"):
        cli.add_argument(flag, type=Path, required=True)
    args = cli.parse_args()
    train(args.base, args.parent, args.out)
