"""Continue the published Medha adapter on mixed tasks with supervised replay."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import torch

from .language_adapter import LowRank, make_adapter, merge, read_adapter, save_adapter
from .language_data import Example, examples
from .model import MedhaTransformer
from .qwen import BASE, REVISION, load_base
from .train_language import SEED, Features, evaluate, features, fit, nll

PARENT = "105ef703a0744eea43c3618b449db12709edb1eaff1d06c5ee466f7436bf934c"
STEPS = 560
LEARNING_RATE = 0.0025
NAMES = ("amber azure coral dune ember flax granite harbor ink jade kite lake lime moon navy opal "
         "pearl quartz rust stone teal umber velvet wheat zinc violet moss sand cobalt mist gold rose "
         "plum ruby jet orchid ochre sage onyx lotus cloud honey silk pepper glow mint").split()


def lessons(split: str) -> list[Example]:
    """Each identity belongs to exactly one split. Change the wording again at test time."""
    spans = {"train": range(24), "dev": range(24, 30), "test": range(30, 40), "audit": range(40, 46)}
    rows = []
    unseen = split == "test"
    audit = split == "audit"
    for i in spans[split]:
        name = NAMES[i]
        first, second, absent = (f"Meter-{start+i}" for start in (130, 430, 730))
        values = [f"{'-' if i%2 else ''}{11+i}.3 mV", f"{'-' if not i%2 else ''}{82-i}.6 mV"]
        if i % 2:
            values.reverse()
        if audit:
            # Break the sign/position correlation in the initial benchmark.
            values = [f"-{i+9}.2 Pa", f"{i+13}.7 Pa"]
        # Counterfactuals hold context fixed. Changing only the requested ID must change the reply.
        readings = f"[1] {first} measured {values[0]}.\n[2] {second} measured {values[1]}."
        for n, target in enumerate((first, second, absent)):
            ask = (f"Tell me the result for {target}." if unseen else
                   (f"Read {target}." if i % 2 else f"Look up the measurement for {target}."))
            if audit:
                ask = f"Which measurement belongs to {target}?"
            answer = "unknown" if n == 2 else f"{values[n]} [{n+1}]"
            rows.append(Example("missing" if n == 2 else "evidence",
                                (readings + "\n" + ask + " Return only value unit [source number] or unknown if absent.",),
                                answer, name))
        alias = f"{name.title()} {i+51}"
        update = f"{name.title()} {i+91}"
        note = f"Rename the folder to {update}." if i % 2 else f"The spare folder is {update}."
        recall = "Which folder holds my drawings? Just its name." if unseen else "Return only the current drawing folder name."
        if audit:
            recall = "Name the folder where I now keep drawings. Use just the name."
        rows.append(Example("recall", (
            f"I keep my drawings in {alias}.", "Understood.", note, "Thanks for the update.",
            "How should I store backups?", "Keep another copy in a separate location.",
            recall
        ), update if i % 2 else alias, name))
        factor, extra = i % 7 + 2, i + 3
        function = "convert_" + name
        request = (f"Implement {function}(x) in Python. Multiply x by {factor}, then add {extra}."
                   if unseen else f"Write Python function {function}(x) returning {factor} times x plus {extra}.")
        if audit:
            request = f"Define {function}(x) in Python. Scale x by {factor} and increase the result by {extra}."
        rows.append(Example("code", (request + " Function only, no Markdown.",),
                            f"def {function}(x):\n    return x * {factor} + {extra}", name))
        minutes = i + 2
        lesson = (f"Teach a beginner how to turn {minutes} minutes into seconds." if unseen else
                  f"Show the conversion of {minutes} minutes to seconds.")
        if audit:
            lesson = f"How many seconds are in {minutes} minutes? Help me understand."
        rows.append(Example("lesson", (
            lesson +
            " Use one equation and explain the conversion factor in one sentence.",),
            f"{minutes} × 60 = {minutes*60} seconds. Each minute contains 60 seconds.", name))
        fields = f"Encode the item {name} with count {extra}." if unseen else f"Item is {name}. Count is {extra}."
        if audit:
            fields = f"Count: {extra}. Item: {name}."
        rows.append(Example("structured", (
            fields +
            " Return compact JSON only with keys item then count.",),
            json.dumps(dict(item=name, count=extra), separators=(",", ":")), name))
    return rows


def curriculum() -> list[Example]:
    """Vary instructions using only training identities, and replay prior skills."""
    main = lessons("train")
    varied = []
    for i in range(24):
        name = NAMES[i]
        code, tutorial = main[7*i+4:7*i+6]
        factor, extra = i % 7 + 2, i + 3
        varied.append(Example("code", (
            f"Create a Python function called convert_{name}(x). Compute x times {factor} plus {extra}. "
            "Only the function definition, with no formatting.",), code.answer, name))
        varied.append(Example("lesson", (
            f"Explain to a student how to express {i+2} minutes in seconds. "
            "Give one equation and a sentence about the conversion factor.",), tutorial.answer, name))
        # Alternate signs independently of source and ask about both records and an absent one.
        labels = [f"Gauge-{i+211}", f"Gauge-{i+511}", f"Gauge-{i+811}"]
        unit = ["V", "mV", "kPa"][i % 3]
        readings = [f"{'-' if (i >> bit) & 1 else ''}{i+13+bit*35}.{(i+bit)%10} {unit}"
                    for bit in range(2)]
        evidence = "\n".join(f"[{k+1}] {labels[k]} measured {readings[k]}." for k in range(2))
        for k, label in enumerate(labels):
            question = f"Find {label}. Answer with value unit [source number] or unknown when missing."
            varied.append(Example("missing" if k == 2 else "evidence", (evidence+"\n"+question,),
                                  "unknown" if k == 2 else f"{readings[k]} [{k+1}]", name))
    # Keep whole groups, including earlier code, measurements, calendar labels and dialogue.
    replay = examples("train", curriculum=2)[:84]
    return main + varied + replay


def adapt(net: MedhaTransformer, adapter: LowRank, data: Features, dev: Features,
          steps: int = STEPS) -> list[dict]:
    if not 1 <= steps <= 1000:
        raise ValueError("Require 1 to 1000 updates.")
    # Supervise the correct tokens, including the stop token, instead of imitating
    # an unadapted model that frequently failed to stop on these instructions.
    adapter.train().requires_grad_(True)
    trace = fit(net, adapter, data, dev, steps, LEARNING_RATE)
    adapter.eval().requires_grad_(False)
    return [{"step": entry["step"], "nll": entry["dev_nll"]} for entry in trace]


def train(base: Path, parent: Path, out: Path) -> dict:
    out.mkdir(exist_ok=False, parents=True)
    net, codec = load_base(base)
    prev = read_adapter(parent, net, PARENT)
    current = copy.deepcopy(prev)
    train_rows, dev_rows = curriculum(), lessons("dev")
    print("Caching frozen states", flush=True)
    data, dev = features(net, codec, train_rows), features(net, codec, dev_rows)
    curve = adapt(net, current, data, dev)
    path = out / "medha-language.pt"
    digest = save_adapter(path, current)
    current = read_adapter(path, net, digest)
    # Hold the tests back until the model has been selected and written.
    test, audit = lessons("test"), lessons("audit")
    held = features(net, codec, test)
    losses = {key: nll(net, model, held) for key, model in
              (("base", make_adapter(net)), ("parent", prev), ("continued", current))}
    print("Held-out loss", losses, flush=True)
    results, audit_results = {}, {}
    layer = net.blocks[-1].feed_forward.down_proj
    original = layer.weight.detach().clone()
    for name, model in (("base", None), ("parent", prev), ("continued", current)):
        layer.weight.copy_(original)
        if model is not None:
            merge(net, model)
        results[name] = evaluate(net, codec, test)
        print(name, results[name], flush=True)
        if model is not None:
            audit_results[name] = evaluate(net, codec, audit)
            print("Audit", name, audit_results[name], flush=True)
    splits = {"train": train_rows, "dev": dev_rows, "test": test, "audit": audit}
    report = {
        "base": BASE, "revision": REVISION, "parent_sha256": PARENT, "adapter_sha256": digest,
        "seed": SEED, "learning_rate": LEARNING_RATE, "torch": str(torch.__version__), "steps": curve[-1]["step"],
        "selected_step": min(curve, key=lambda x: x["nll"])["step"], "curve": curve,
        "trainable_parameters": sum(p.numel() for p in current.parameters()),
        "audit_exact_match": audit_results, "supervised_tokens": len(data.targets), "test_nll": losses, "exact_match": results,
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
