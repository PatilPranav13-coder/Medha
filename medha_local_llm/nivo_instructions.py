"""Offline continuation and evaluation on disjoint multilingual instructions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from medha_local_llm import instruction_data, nivo_numbers, nivo_transfer, train
from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_pilot import serialize


def continue_pilot(source: Path, out: Path, *, steps: int, rate: float,
                   refine: bool = False, transfer: bool = False, dialogue: bool = False,
                   recall: bool = False) -> dict:
    if sum((refine, transfer, dialogue, recall)) > 1:
        raise ValueError("Choose only one continuation recipe.")
    if steps < 1:
        raise ValueError("Steps must be positive.")
    before = nivo_transfer.digest(source)
    _, vocab = load_checkpoint(source, "cpu")
    if not vocab.digit_bytes:
        raise ValueError("Start with a v3 decimal checkpoint.")
    out.mkdir(parents=True, exist_ok=False)
    data, valid, child = out / "train.jsonl", out / "validation.jsonl", out / "nivo-instructions.pt"
    if recall:
        from medha_local_llm import recall_data
        rows, held = recall_data.datasets()
    elif transfer or dialogue:
        from medha_local_llm import transfer_data
        rows, held = transfer_data.dialogue_datasets() if dialogue else transfer_data.datasets()
    else:
        rows, held = instruction_data.datasets(refine=refine)
    data.write_bytes(serialize(rows))
    valid.write_bytes(serialize(held))
    train.main(["--warm-start", str(source), "--checkpoint", str(child), "--tokenizer-version", "3",
                "--format", "jsonl", "--corpus", str(data), "--validation-corpus", str(valid),
                "--validation-every", "300", "--deduplicate", "--steps", str(steps), "--batch-size", "16",
                "--learning-rate", str(rate), "--supervised-only", "--numeric-copy-weight", "0.04"])
    _, restored = load_checkpoint(child, "cpu")
    info = torch.load(child, weights_only=True, map_location="cpu")["training"]
    if (before != nivo_transfer.digest(source) or before != info["warm_start_sha256"]
            or vocab.state() != restored.state() or info["corpus_sha256"] != nivo_transfer.digest(data)
            or info["validation_sha256"] != nivo_transfer.digest(valid)):
        raise ValueError("Parent, tokenizer or corpus changed during continuation.")
    return {"training": info, "checkpoint_sha256": nivo_transfer.digest(child)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="Fresh training directory.")
    action.add_argument("--evaluate", type=Path, help="New aggregate metrics file.")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--learning-rate", type=float, default=0.00055)
    recipe = parser.add_mutually_exclusive_group()
    recipe.add_argument("--transfer", action="store_true", help="Rehearse lists, substitutions and multilingual dialogue.")
    recipe.add_argument("--recall", action="store_true", help="Practice varied word recall and list comparisons.")
    recipe.add_argument("--dialogue", action="store_true", help="Practice stopping after each reply and recalling context.")
    recipe.add_argument("--refine", action="store_true", help="Use the focused follow-up recipe.")
    args = parser.parse_args()
    if (args.refine or args.transfer or args.dialogue or args.recall) and not args.out:
        parser.error("A training recipe requires --out")
    torch.set_num_threads(1)
    if args.out:
        result = continue_pilot(args.source, args.out, steps=args.steps, rate=args.learning_rate, refine=args.refine,
                                transfer=args.transfer, dialogue=args.dialogue, recall=args.recall)
        path = args.out / "training.json"
    else:
        path = args.evaluate
        result = nivo_numbers.evaluate(args.source, suites=instruction_data.test_sets())
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
