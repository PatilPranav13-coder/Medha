"""Measure tokenizer training and held-out encoding on a local file manifest."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import unicodedata
from pathlib import Path

from .tokenizer import TOKENIZER_VERSION, TOKENIZER_VERSIONS
from .tokenizer_corpus import Corpus, add_balance_argument, load_corpus

SIZES = (4096, 8192, 16384, 32768)


def evaluate(corpus: Corpus, size: int, *, version: int = TOKENIZER_VERSION, repeats: int = 3,
             min_frequency: int = 2) -> dict:
    if repeats < 1 or not corpus.heldout:
        raise ValueError("Positive repeats and heldout files are required.")
    start = time.perf_counter()
    tokenizer = corpus.fit(size, version=version, min_frequency=min_frequency)
    train_seconds = time.perf_counter() - start
    # ru_maxrss is a process high-water mark. For comparisons invoke one
    # size per fresh process. Measure before encoding any held-out text.
    peak = None
    if sys.platform in ("linux", "darwin"):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "linux":
            peak *= 1024
    languages: dict[str, dict] = {}
    for doc in corpus.heldout:
        row = languages.setdefault(doc.language, dict(characters=0, tokens=0, files=0,
                                                    round_trips=0, encode_seconds=0.0))
        durations = []
        for _ in range(repeats):
            start = time.perf_counter()
            ids = tokenizer.encode(doc.text)
            durations.append(time.perf_counter() - start)
        row["encode_seconds"] += statistics.median(durations)
        row["characters"] += len(doc.text)
        row["tokens"] += len(ids)
        row["files"] += 1
        row["round_trips"] += int(tokenizer.decode(ids) == doc.text)
    totals = {key: sum(row[key] for row in languages.values()) for key in next(iter(languages.values()))}
    for row in [*languages.values(), totals]:
        row["tokens_per_1000_chars"] = 1000 * row["tokens"] / row["characters"]
        row["round_trip_accuracy"] = row["round_trips"] / row["files"]
    return {"requested_size": size, "actual_size": tokenizer.vocab_size,
            "train_seconds": train_seconds, "process_peak_bytes_after_fit": peak,
            "languages": languages, "total": totals}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--sizes", nargs="+", type=int, default=SIZES)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--tokenizer-version", type=int, choices=TOKENIZER_VERSIONS, default=TOKENIZER_VERSION)
    add_balance_argument(parser)
    args = parser.parse_args(argv)
    corpus = load_corpus(args.manifest, require_heldout=True, balance=args.tokenizer_balance)
    runs = [evaluate(corpus, size, version=args.tokenizer_version, repeats=args.repeats,
                     min_frequency=args.min_frequency) for size in args.sizes]
    print(json.dumps({
        "version": args.tokenizer_version, "unicode": unicodedata.unidata_version,
        "profile": args.tokenizer_balance, "encoding": "shortest" if args.tokenizer_version == 3 or corpus.shortest else "ranked",
        "training_sha256": corpus.training_sha256, "min_frequency": args.min_frequency,
        "heldout_sha256": corpus.heldout_sha256,
        "training_weights": {doc.language: doc.weight for doc in corpus.training},
        "encoding_repeats": args.repeats, "runs": runs,
    }, indent=2, ensure_ascii=False))
    if any(run["total"]["round_trip_accuracy"] != 1 for run in runs):
        raise SystemExit("Round-trip mismatch in held-out data.")


if __name__ == "__main__":
    main()
