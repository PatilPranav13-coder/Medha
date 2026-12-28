"""Compare Nivaru's two multilingual recipes on a local benchmark and emit CSV.

Use the uniform.json or transfer.json manifest from prepare_tokenizer_domains.
Fail if a target group regresses, either fit underfills, or a round trip fails.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from medha_local_llm.eval_tokenizer import evaluate
from medha_local_llm.tokenizer_corpus import MULTILINGUAL, load_corpus

SIZES = (32768, 65536, 131072)
TARGETS = {"ml", "ta", "ar", "ja", "zh_CN", "chat_ja", "chat_zh"}


def compare(size: int, before: dict, after: dict) -> list[list]:
    for result in (before, after):
        if result["actual_size"] != size:
            raise ValueError(f"Insufficient training data for {size} entries.")
        if result["total"]["round_trip_accuracy"] != 1:
            raise ValueError("Held-out text failed to round-trip.")
    old, new = before["languages"], after["languages"]
    if old.keys() != new.keys() or not TARGETS.issubset(old):
        raise ValueError("Expected matching benchmark groups including all target languages.")
    rows = []
    for group, a in old.items():
        b = new[group]
        if (a["characters"], a["files"]) != (b["characters"], b["files"]):
            raise ValueError("Mismatched evaluation sample.")
        rows.append([size, group, a["files"], a["characters"], a["tokens"], b["tokens"],
                     round(a["tokens_per_1000_chars"], 4), round(b["tokens_per_1000_chars"], 4),
                     round(100 * (b["tokens"] / a["tokens"] - 1), 4)])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    args = parser.parse_args()
    before = load_corpus(args.manifest, require_heldout=True, balance="ja-zh-code")
    before.unicode_v2 = True  # Reproduce the tagged, ranked v2 baseline.
    after = load_corpus(args.manifest, require_heldout=True, balance=MULTILINGUAL)
    if before.heldout_sha256 != after.heldout_sha256 or (
        [(d.language, d.text) for d in before.training] != [(d.language, d.text) for d in after.training]
    ):
        parser.error("Corpus changed between reads.")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["vocabulary", "group", "files", "characters", "before_tokens", "after_tokens",
                     "before_per_1000", "after_per_1000", "change_percent"])
    failures = []
    for size in args.sizes:
        a = evaluate(before, size, version=2, repeats=1)
        b = evaluate(after, size, version=2, repeats=1)
        writer.writerows(compare(size, a, b))
        for label, row in a["languages"].items():
            if label in TARGETS or label.startswith("transfer_"):
                if b["languages"][label]["tokens"] > row["tokens"]:
                    failures.append(f"{size}/{label}")
    if failures:
        raise SystemExit("Compression regressed for " + ", ".join(failures))


if __name__ == "__main__":
    main()
