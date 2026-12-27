"""Compare tokenizer generations on one immutable local corpus. No model training."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from array import array
from pathlib import Path

from medha_local_llm.tokenizer import ByteBPETokenizer
from medha_local_llm.tokenizer_corpus import Corpus, load_corpus

SIZES = (8192, 16384, 32768)
PROFILES = {"v1": 1, "v2": 2, "v2-shortest": 2, "v3": 3}


def measure(corpus: Corpus, fitted: ByteBPETokenizer, output: Path, sizes=SIZES) -> dict:
    # Each greedy merge is independent of the remaining budget. Rebuild
    # each prefix so the vocabulary, encoder and special IDs all agree.
    if not corpus.heldout or len({d.language for d in corpus.heldout}) != len(corpus.heldout):
        raise ValueError("The paired benchmark expects one held-out file per group.")
    result = {}
    for size in sizes:
        state = fitted.state()
        budget = size - 256 - len(fitted.special_token_ids)
        if not 0 <= budget <= len(fitted.merges):
            raise ValueError(f"Corpus cannot supply a vocabulary of {size}.")
        state["merges"] = state["merges"][:budget]
        tok = type(fitted).from_state(state)
        if tok.vocab_size != size:
            raise ValueError("Unexpected vocabulary size.")
        payload = json.dumps(tok.state(), separators=(",", ":")).encode()
        (output / f"{size}.vocab").write_bytes(payload)
        dig = hashlib.sha256()
        groups = {}
        elapsed = 0.0
        reserved = set(tok.special_token_ids.values())
        for doc in corpus.heldout:
            start = time.perf_counter()
            ids = tok.encode(doc.text)
            elapsed += time.perf_counter() - start
            if tok.decode(ids) != doc.text or reserved.intersection(ids):
                raise ValueError(f"Unsafe encoding for {doc.language} at {size}.")
            encoded = array("I", ids)
            if sys.byteorder != "little":
                encoded.byteswap()
            dig.update(encoded.tobytes())
            row = groups.setdefault(doc.language, {"chars": 0, "tokens": 0})
            row["chars"] += len(doc.text)
            row["tokens"] += len(ids)
        result[str(size)] = dict(groups=groups, encoding_s=elapsed, round_trips=len(corpus.heldout),
                                 vocab_sha256=hashlib.sha256(payload).hexdigest(), ids_sha256=dig.hexdigest())
    return result


def run(manifest: Path, output: Path, profile: str) -> None:
    corpus = load_corpus(manifest, require_heldout=True)
    corpus.shortest = profile == "v2-shortest"
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    fitted = corpus.fit(max(SIZES), version=PROFILES[profile])
    duration = time.perf_counter() - start
    results = measure(corpus, fitted, output)
    report = dict(profile=profile, training=corpus.training_sha256, heldout=corpus.heldout_sha256,
                  fit_s=duration, sizes=results)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("profile", choices=PROFILES)
    args = parser.parse_args()
    run(args.manifest, args.output, args.profile)


if __name__ == "__main__":
    main()
