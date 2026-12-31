"""Count intercepted earlier prompts. The underlying Phase 1 weights are frozen."""

import argparse
import json
from pathlib import Path

import torch

from medha_local_llm.instruction_data import flatten, test_sets
from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_transfer import digest
from medha_local_llm.studio import respond
from medha_local_llm.studio_model import Studio, load_studio
from scripts.audit_depth import suites
from scripts.audit_local import sets
from scripts.audit_phase1 import cases
from scripts.audit_reasoning import tasks


def retention(studio: Studio, extra: dict | None = None) -> dict:
    known = {name: flatten(group) for name, group in suites().items()}
    paired = {k: known.pop(k) for k in ("familiar", "unfamiliar", "fresh", "tutoring", "english", "dialogue")}
    paired.update(sets())
    if extra:
        paired.update({k: v for k, v in extra.items() if k != "threshold"})
    paired.update({"instructions_" + k: v for k, v in test_sets()["new_instructions"].items()})
    checks = {
        "paired": paired,
        "code_and_equations": known,
        "phase1": cases(),
        "reasoning": tasks(),
        "earlier": {k: flatten(v) for k, v in test_sets().items()},
    }
    result = {}
    for label, groups in checks.items():
        counts = dict(cases=0, turns=0, interceptions=[])
        for name, rows in groups.items():
            counts["cases"] += len(rows)
            for i, row in enumerate(rows):
                q = a = ""
                for j in range(0, len(row), 2):
                    s = row[j]["content"]
                    counts["turns"] += 1
                    if respond(studio, s, q, a):
                        counts["interceptions"].append((name, i, j // 2))
                    q, a = s, row[j + 1]["content"]
        result[label] = counts
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("studio", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    base, _ = load_checkpoint(args.parent, "cpu")
    groups = retention(load_studio(args.studio, args.parent, base))
    print(json.dumps(dict(sha256=digest(args.studio), groups=groups), indent=2))
    if any(k["interceptions"] for k in groups.values()):
        raise SystemExit("Check changes to earlier requests.")
