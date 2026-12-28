"""Check new phrasing, reversed operands and generated history without executing generated code."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from medha_local_llm import nivo_numbers, remember, transfer_cases
from medha_local_llm.nivo_pilot import serialize
from scripts.audit_nivo_instructions import play


def audit(checkpoint: Path) -> dict:
    # Separate suites retain the "lists" key that enables syntax-tree checks.
    suites = {name: {"lists": rows} for name, rows in transfer_cases.programs().items()}
    suites["equations"] = transfer_cases.equations()
    report = nivo_numbers.evaluate(checkpoint, suites=suites)
    net, vocab = nivo_numbers.load_checkpoint(checkpoint, "cpu")
    net.eval()
    report["dialogues"] = {}
    for label, groups in (
        ("name_changes", remember.conversations("test")),
        ("new_names", remember.conversations("new_names")),
        ("tutoring", remember.tutoring("test")),
        ("previous", {"English": transfer_cases.previous_dialogues()}),
    ):
        result = {}
        for language, rows in groups.items():
            scores = [play(net, vocab, row) for row in rows]
            result[language] = {
                "sha256": hashlib.sha256(serialize(rows)).hexdigest(),
                "total": len(rows),
                "all_turns": sum(complete for complete, _ in scores),
                "last": sum(last for _, last in scores),
            }
        report["dialogues"][label] = result
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(audit(args.checkpoint), indent=2))
