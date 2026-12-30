"""Measure generated answers, model-only proposals and held-out structural contexts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_pilot import dialogue
from medha_local_llm.nivo_transfer import digest
from medha_local_llm.phase1 import PhasePointer, verify
from medha_local_llm.phase1_data import conditions, questions
from medha_local_llm.retain_data import extended, flatten
from medha_local_llm.train import check_splits
from medha_local_llm.train_core import signature
from medha_local_llm.train_phase1 import measure
from scripts.audit_depth import play_batch
from scripts.audit_retention_transfer import probes


def outside():
    """Different phrasings and operations beyond the constrained grammar."""
    pairs = [
        ("I bought seven packs of six pencils each. How many pencils did I buy?", "42"),
        ("A dozen cartons hold a dozen eggs apiece. How many eggs are there?", "144"),
        ("Divide 345 by five.", "69"),
        ("How many sets of 12 fit in 144?", "12"),
        ("Three times a number is 72. What is the number?", "24"),
        ("If 7x - 2 = 33, find x.", "5"),
        ("An item costs 79 dollars. What do 13 items cost in dollars?", "1027"),
        ("What's the product of 45 and 18?", "810"),
        ("Jaya isn't late. Is Jaya late?", "No"),
        ("Sol is awake. Does that tell us that Kim is awake?", "Unknown"),
        ("No one who skates is slow. Isa skates. Is Isa slow?", "No"),
        ("Kavi is brave. Is it false that Kavi is brave?", "No"),
    ]
    return [dialogue(q, a) for q, a in pairs]


def cases():
    groups = questions("test")
    groups["previous_products"] = extended("test")["products"]
    groups.update(probes())
    groups["open_wording"] = outside()
    check_splits(flatten(questions("train")) + flatten(questions("validation")), flatten(groups))
    return groups


@torch.inference_mode()
def audit(path: Path) -> dict:
    net, tok = load_checkpoint(path, "cpu")
    pointer = net.word_pointer
    result = {"sha256": digest(path), "generated": {}}
    if isinstance(pointer, PhasePointer):
        result["held_out_patterns"] = measure(pointer.reasoner, [conditions(n, "test") for n in (3, 4)])
    groups = cases()
    answers = iter(play_batch(net, tok, [r for rows in groups.values() for r in rows]))
    for k, rows in groups.items():
        hits = [next(answers)[0] for _ in rows]
        scores = dict(total=len(rows), exact=sum(hits), matches=hits, sha256=signature(rows))
        if isinstance(pointer, PhasePointer):
            parsed = proposed = correct = accepted = errors = 0
            for row in rows:
                text = row[0]["content"]
                task = pointer.interpret(text)
                if task is None:
                    continue
                parsed += 1
                guess = pointer.propose(task)
                if guess is not None:
                    proposed += 1
                    match = guess[0] == row[1]["content"]
                    correct += int(match)
                    if verify(task, guess[0]):
                        accepted += 1
                        errors += int(not match)
            scores.update(
                parsed=parsed,
                proposed=proposed,
                correct_before_verification=correct,
                accepted=accepted,
                accepted_errors=errors,
            )
        result["generated"][k] = scores
    return result


def compare(left: dict, right: dict) -> dict:
    """Count regressions per prompt instead of inferring them from totals."""
    if left.keys() != right.keys():
        raise ValueError("Different evaluation groups.")
    changes = {}
    for k, a in left.items():
        b = right[k]
        if a["sha256"] != b["sha256"]:
            raise ValueError("Holdout changed.")
        pairs = list(zip(a["matches"], b["matches"], strict=True))
        changes[k] = dict(
            total=len(pairs),
            before=a["exact"],
            after=b["exact"],
            lost=sum(x and not y for x, y in pairs),
            gained=sum(y and not x for x, y in pairs),
        )
    return changes


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--baseline", type=Path, help="Prior JSON from this command")
    args = p.parse_args()
    report = audit(args.checkpoint)
    if args.baseline:
        previous = json.loads(args.baseline.read_text())
        report["baseline_sha256"] = previous["sha256"]
        report["changes"] = compare(previous["generated"], report["generated"])
    print(json.dumps(report, indent=2))
