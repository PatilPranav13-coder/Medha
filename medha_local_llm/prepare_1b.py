"""Prepare Medha-native pretraining data from local, approved starter-pack records."""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import sqlite3
import sys
import tempfile
import unicodedata
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from medha_local_llm.tokenizer import BYTE_VOCAB_SIZE, SPECIAL_TOKENS, ByteBPETokenizer, _PRETOKEN

SPLITS = ("train", "validation")


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))


def records(path: Path) -> Iterator[tuple[str, str, str, str, str | None]]:
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                provenance = row["provenance"]
                if row["schema_version"] != "1.0.0":
                    raise ValueError("unknown pretraining schema version")
                split = row["dataset_split"]
                if split not in (*SPLITS, "test"):
                    raise ValueError("expected a curated dataset_split")
                record_id, text = row["record_id"], row["text"]
                source = provenance["source_dataset"]
                cluster = provenance.get("duplicate_cluster_id")
                if not all(isinstance(x, str) and x.strip() for x in
                           (record_id, text, source, provenance["underlying_license"])):
                    raise ValueError("missing record ID, content, provider or licence")
                if split != "test" and provenance["usage_status"] not in {"approved", "approved_with_attribution"}:
                    raise ValueError("record is not approved for use")
                if split != "test" and provenance["usage_status"] == "approved_with_attribution" and not provenance.get("attribution_text"):
                    raise ValueError("attribution was required but not supplied")
                if cluster is not None and (not isinstance(cluster, str) or not cluster.strip()):
                    raise ValueError("invalid duplicate cluster ID")
                yield record_id, split, text, source, cluster
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise ValueError(f"{path.name}:{line_no}: {exc}") from exc


def learn_bpe(pieces: Counter[str], size: int, min_frequency: int = 2) -> ByteBPETokenizer:
    """Use weighted unique pieces and update only words touched by each merge."""
    minimum = BYTE_VOCAB_SIZE + len(SPECIAL_TOKENS)
    if not minimum <= size <= 32768 or min_frequency < 1:
        raise ValueError("Invalid tokenizer size or merge frequency.")
    words = [list(piece.encode("utf-8")) for piece in pieces]
    frequencies = list(pieces.values())
    weights: Counter[tuple[int, int]] = Counter()
    users: dict[tuple[int, int], set[int]] = defaultdict(set)
    token_bytes = [bytes((value,)) for value in range(BYTE_VOCAB_SIZE)]
    for index, word in enumerate(words):
        for pair, count in Counter(zip(word, word[1:])).items():
            weights[pair] += frequencies[index] * count
            users[pair].add(index)

    def key(pair: tuple[int, int]) -> tuple[int, bytes, tuple[int, int]]:
        return -weights[pair], token_bytes[pair[0]] + token_bytes[pair[1]], pair

    heap = [key(pair) for pair in weights]
    heapq.heapify(heap)
    merges = []
    for _ in range(size - minimum):
        while heap:
            frequency, _, pair = heapq.heappop(heap)
            if frequency == -weights[pair]:
                break
        else:
            break
        if -frequency < min_frequency:
            break
        token_id = len(token_bytes)
        token_bytes.append(token_bytes[pair[0]] + token_bytes[pair[1]])
        merges.append(pair)
        touched = set()
        for index in tuple(users[pair]):
            word = words[index]
            old = Counter(zip(word, word[1:]))
            output: list[int] = []
            offset = 0
            while offset < len(word):
                if offset + 1 < len(word) and (word[offset], word[offset + 1]) == pair:
                    output.append(token_id)
                    offset += 2
                else:
                    output.append(word[offset])
                    offset += 1
            words[index] = output
            new = Counter(zip(output, output[1:]))
            for changed in old.keys() | new.keys():
                difference = new[changed] - old[changed]
                if not difference:
                    continue
                weights[changed] += frequencies[index] * difference
                if new[changed]:
                    users[changed].add(index)
                else:
                    users[changed].discard(index)
                    if not users[changed]:
                        del users[changed]
                if not weights[changed]:
                    del weights[changed]
                touched.add(changed)
        for changed in touched:
            if weights[changed]:
                heapq.heappush(heap, key(changed))
        if len(heap) > 4 * len(weights) + 1000:
            heap = [key(pair) for pair in weights]
            heapq.heapify(heap)
    return ByteBPETokenizer(merges)


def prepare(source: Path | Sequence[Path], out: Path, vocab_size: int, sample_bytes: int,
            min_merge_frequency: int = 2, *, tokenizer_path: Path | None = None) -> dict:
    sources = [source] if isinstance(source, Path) else source
    if not sources:
        raise ValueError("Provide at least one input shard.")

    def rows() -> Iterator[tuple[str, str, str, str, str | None]]:
        for path in sources:
            yield from records(path)

    if out.exists() or out.is_symlink() or sample_bytes < 1:
        raise ValueError("Output must be new and tokenizer sample size must be positive.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as directory:
        scratch = Path(directory)
        pieces: Counter[str] = Counter()
        remaining = sample_bytes if tokenizer_path is None else 0
        staged = scratch / "approved.jsonl"
        # Inspect every split before learning BPE. Test rows contribute only to
        # the temporary fingerprint index, never to tokenizer or token streams.
        # Spooling approved rows also prevents input changes between passes from
        # invalidating the leakage check and keeps corpus-sized data off the heap.
        with closing(sqlite3.connect(scratch / "seen.sqlite3")) as seen, staged.open("w", encoding="utf-8") as spool:
            seen.execute("CREATE TABLE seen (id TEXT PRIMARY KEY, digest TEXT UNIQUE, cluster TEXT, split TEXT)")
            seen.execute("CREATE INDEX cluster_idx ON seen(cluster)")
            for index, (record_id, split, text, dataset, cluster) in enumerate(rows(), 1):
                normal = normalize(text)
                digest = hashlib.sha256(normal.strip().encode("utf-8")).hexdigest()
                if cluster and seen.execute("SELECT 1 FROM seen WHERE cluster=? AND split<>?", (cluster, split)).fetchone():
                    raise ValueError("A known near-duplicate cluster crosses train, validation, or test splits.")
                try:
                    seen.execute("INSERT INTO seen VALUES (?, ?, ?, ?)", (record_id, digest, cluster, split))
                except sqlite3.IntegrityError as exc:
                    raise ValueError("Duplicate record ID or content in train, validation, or held-out test input.") from exc
                if split != "test":
                    spool.write(json.dumps([record_id, split, normal, dataset, cluster], ensure_ascii=False) + "\n")
                    if split == "train" and remaining:
                        sample = normal.encode("utf-8")[:remaining]
                        pieces.update(_PRETOKEN.findall(sample.decode("utf-8", errors="ignore")))
                        remaining -= len(sample)
                if index % 10000 == 0:
                    seen.commit()
        if tokenizer_path is None:
            tokenizer = learn_bpe(pieces, vocab_size, min_frequency=min_merge_frequency)
            if tokenizer.vocab_size != vocab_size:
                raise ValueError(f"Only {tokenizer.vocab_size} of {vocab_size} tokens learned; increase or diversify the training sample.")
            tokenizer_bytes = json.dumps(tokenizer.state(), separators=(",", ":")).encode("utf-8")
        else:
            # Token IDs already index the checkpoint's embedding table. Preserve the file digest, too.
            tokenizer_bytes = tokenizer_path.read_bytes()
            state = json.loads(tokenizer_bytes)
            if not isinstance(state, dict) or set(state) != {"version", "merges"}:
                raise ValueError("Expected a native tokenizer.json")
            tokenizer = ByteBPETokenizer.from_state(state)
            if not 1 <= vocab_size <= 32768 or tokenizer.vocab_size != vocab_size:
                raise ValueError("Frozen tokenizer vocabulary differs from the requested vocabulary")
        built = scratch / "data"
        built.mkdir()
        (built / "tokenizer.json").write_bytes(tokenizer_bytes)
        hashes = {split: hashlib.sha256() for split in SPLITS}
        token_counts: Counter[str] = Counter()
        # A scientific corpus repeats many lexical pieces. Bound this per-tokenizer
        # cache so re-encoding the same unit or word does not repeat the merge scan.
        encode_piece = lru_cache(maxsize=65536)(tokenizer._encode_piece)
        document_counts: Counter[str] = Counter()
        source_counts: dict[str, Counter[str]] = {split: Counter() for split in SPLITS}
        with (
            staged.open(encoding="utf-8") as spool,
            (built / "train.bin").open("wb") as train,
            (built / "validation.bin").open("wb") as validation,
        ):
            streams = {"train": train, "validation": validation}
            for line in spool:
                _, split, normal, dataset, _ = json.loads(line)
                ids = array("h", [tokenizer.bos_token_id])
                for piece in _PRETOKEN.finditer(normal):
                    ids.extend(encode_piece(piece.group()))
                ids.append(tokenizer.eos_token_id)
                if sys.byteorder != "little":
                    ids.byteswap()
                raw = ids.tobytes()
                streams[split].write(raw)
                hashes[split].update(raw)
                document_counts[split] += 1
                source_counts[split][dataset] += 1
                token_counts[split] += len(ids)
        if any(not token_counts[split] for split in SPLITS):
            raise ValueError("Both train and validation must contain approved documents.")
        manifest = {
            "format": "medha-token-stream-i16le-v1",
            "vocab_size": vocab_size,
            "tokenizer_sha256": hashlib.sha256(tokenizer_bytes).hexdigest(),
            "splits": {split: {
                "tokens": token_counts[split],
                "documents": document_counts[split],
                "document_sources": dict(source_counts[split]),
                "sha256": hashes[split].hexdigest(),
            } for split in SPLITS},
        }
        (built / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        built.rename(out)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True,
                        help="Approved pretraining JSONL shard with explicit splits; repeat for more shards")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--sample-bytes", type=int, default=8 * 1024 * 1024)
    parser.add_argument("--min-merge-frequency", type=int, default=2,
                        help="Minimum observed training occurrences required for a BPE merge")
    parser.add_argument("--tokenizer", type=Path, help="Reuse the native tokenizer.json associated with an existing model")
    args = parser.parse_args()
    print(json.dumps(prepare(args.input, args.out, args.vocab_size, args.sample_bytes,
                             args.min_merge_frequency, tokenizer_path=args.tokenizer), indent=2))


if __name__ == "__main__":
    main()
