"""Post-selection probes for polarity, missing evidence and changed phrasing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_pilot import dialogue
from medha_local_llm.nivo_transfer import digest
from medha_local_llm.train_core import signature
from scripts.audit_depth import play_batch


def probes():
    groups = {"same_form": [], "changed_wording": [], "two_facts": []}
    people = "Corin Imani Edie Danilo Zoya Remy Orson Giulia".split()
    traits = "punctual cheerful careful curious patient observant helpful inventive".split()
    for i, (name, trait) in enumerate(zip(people, traits, strict=True)):
        other = people[(i + 1) % len(people)]
        for who, negation, label in ((name, "", "Yes"), (name, "not ", "No"), (other, "", "Unknown")):
            fact = f"{who} is {negation}{trait}."
            groups["same_form"].append(dialogue(f"{fact} Is {name} {trait}?", label))
            groups["changed_wording"].append(dialogue(f"{fact} Is it true that {name} is {trait}?", label))
            distractor = f"{other} is {traits[(i + 3) % len(traits)]}."
            prefix = f"{fact} {distractor}" if i % 2 else f"{distractor} {fact}"
            groups["two_facts"].append(dialogue(f"{prefix} Is {name} {trait}?", label))
    return groups


def audit(path: Path) -> dict:
    net, tok = load_checkpoint(path, "cpu")
    groups = probes()
    rows = [r for batch in groups.values() for r in batch]
    result = {"sha256": digest(path), "tasks": signature(rows)}
    for mode in ("integrated", "bare"):
        if mode == "bare":
            net.retained = None
            net.word_pointer = None
        matches = iter(play_batch(net, tok, rows))
        result[mode] = {}
        for name, batch in groups.items():
            correct = [next(matches)[0] for _ in batch]
            # Each triple shares a question but requires all three answers.
            result[mode][name] = dict(
                exact=sum(correct),
                total=len(batch),
                complete_triples=sum(all(correct[i : i + 3]) for i in range(0, len(batch), 3)),
                matches=correct,
            )
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps([audit(Path(p)) for p in sys.argv[1:]], indent=2))
