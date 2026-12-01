"""Prepare, blind or score a paired scientific evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .protocol import blind, prepare
from .report import score


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    make = commands.add_parser("prepare", help="Freeze the cases and export identical requests for both models.")
    make.add_argument("--cases", type=Path, required=True)
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--max-output-words", type=int, default=350)
    make.add_argument("--max-output-tokens", type=int, default=1024)
    compare = commands.add_parser("blind", help="Prepare a reviewer packet from independent answer files.")
    compare.add_argument("--run", type=Path, required=True)
    compare.add_argument("--left", type=Path, required=True)
    compare.add_argument("--right", type=Path, required=True)
    compare.add_argument("--left-model", required=True)
    compare.add_argument("--right-model", required=True)
    grade = commands.add_parser("score", help="Report paired results and all unanswered or failed cases.")
    grade.add_argument("--run", type=Path, required=True)
    grade.add_argument("--judgments", type=Path, required=True)
    grade.add_argument("--out", type=Path, help="Write Markdown and JSON into a new directory.")
    args = cli.parse_args()
    try:
        if args.command == "prepare":
            result = prepare(args.cases, args.out, words=args.max_output_words, tokens=args.max_output_tokens)
        elif args.command == "blind":
            result = blind(args.run, args.left, args.right, args.left_model, args.right_model)
        else:
            result = score(args.run, args.judgments, args.out)
    except (OSError, ValueError, KeyError) as exc:
        cli.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
