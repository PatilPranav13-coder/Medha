"""Separate prompts authored after the decimal pilot stopped. No weight updates."""
import json
import sys
from pathlib import Path

import torch

from medha_local_llm import nivo_numbers as n


def audit() -> dict[str, list[n.Conversation]]:
    rows = {name: [] for name in ("scalar", "compound", "lists", "equation", "correction")}
    for a, b in zip(n.UNSEEN, n.UNSEEN[3:] + n.UNSEEN[:3]):
        for op, (sign, _) in n.coding_pilot.OPERATIONS.items():
            rows["scalar"].append(n.dialogue(f"Write only the Python definition of solve(x). It must {op} {a}.",
                                              f"def solve(x):\n    return x {sign} {a}\n"))
        for sign, action in (("+", "add"), ("-", "subtract")):
            rows["compound"].append(n.dialogue(f"Create solve(x) in Python. Scale x by {a} and {action} {b}.",
                                                f"def solve(x):\n    return x * {a} {sign} {b}\n"))
        for i, phrase in enumerate(("greater than", "less than")):
            for j, op in enumerate(("sum", "count", "keep", "square")):
                q = f"Please define a Python function solve(xs). Its job is to {op} all numbers {phrase} {a}."
                rows["lists"].append(n.dialogue(q, n.lists(a, test=True)[8 * i + 2 * j][-1]["content"]))
        for quantity, left, u, right, v, symbol, op, unit in n.FORMULAS:
            q = f"Show the unsolved {quantity} formula for {right} = {b} {v} and {left} = {a} {u}."
            rows["equation"].append(n.dialogue(q, f"{symbol} = ({a} {op} {b}) {unit}"))
        for first in (True, False):
            row = n.correction(a, b, first=first, test=True)
            row[-2]["content"] = "Repeat my original voltage." if first else "Repeat my latest voltage."
            rows["correction"].append(row)
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    groups = audit()
    seen = {n.train.prompt_key(r) for extra in (False, True) for r in n.training_rows(consolidate=extra)}
    seen.update(n.train.prompt_key(r) for g in n.probes().values() for batch in g.values() for r in batch)
    for group in groups.values():
        for row in group:
            if n.train.prompt_key(row) in seen:
                raise ValueError("Audit overlaps prior prompts.")
            seen.add(n.train.prompt_key(row))
    results = {}
    for source in sys.argv[1:]:
        net, tok = n.load_checkpoint(Path(source), "cpu")
        net.eval()
        results[n.nivo_transfer.digest(Path(source))] = n.nivo_pilot.score(net, tok, groups)
    print(json.dumps(results, indent=2))
