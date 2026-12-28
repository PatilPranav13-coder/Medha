"""Prepare Nivaru-native pretraining data from local, approved starter-pack records."""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import tempfile
import unicodedata
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import closing
from itertools import chain
from pathlib import Path

from medha_local_llm.token_stream import V1, V2, WIDTHS, encode_ids
from medha_local_llm.tokenizer import (
    BYTE_VOCAB_SIZE, MAX_VOCAB_SIZE, TOKENIZER_VERSION, TOKENIZER_VERSIONS,
    learn_bpe, pretokenize, special_tokens,
)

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
                expected_hash = provenance.get("content_sha256")
                if expected_hash is not None:
                    actual_hash = hashlib.sha256(normalize(text).strip().encode("utf-8")).hexdigest()
                    if not isinstance(expected_hash, str) or expected_hash != actual_hash:
                        raise ValueError("content SHA-256 does not match normalized record text")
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


def prepare(
    source: Path | Sequence[Path], out: Path, vocab_size: int, sample_bytes: int, *,
    tokenizer_version: int = TOKENIZER_VERSION, stream_format: str = V2,
) -> dict:
    """Choose the stream width independently of the tokenizer and its token IDs."""
    if stream_format not in (V1, V2):
        raise ValueError("Unknown token stream format.")
    minimum = BYTE_VOCAB_SIZE + len(special_tokens(tokenizer_version))
    limit = 32768 if stream_format == V1 else MAX_VOCAB_SIZE
    if type(vocab_size) is not int or not minimum <= vocab_size <= limit:
        width = WIDTHS[stream_format] * 8
        raise ValueError(f"Signed int{width} preparation requires {minimum} to {limit} tokens.")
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
        remaining = sample_bytes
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
                        pieces.update(pretokenize(sample.decode("utf-8", errors="ignore"), version=tokenizer_version))
                        remaining -= len(sample)
                if index % 10000 == 0:
                    seen.commit()
        tokenizer = learn_bpe(pieces, vocab_size, version=tokenizer_version)
        if tokenizer.vocab_size != vocab_size:
            raise ValueError(f"Only {tokenizer.vocab_size} of {vocab_size} tokens learned; increase or diversify the training sample.")
        built = scratch / "data"
        built.mkdir()
        tokenizer_bytes = json.dumps(tokenizer.state(), separators=(",", ":")).encode("utf-8")
        (built / "tokenizer.json").write_bytes(tokenizer_bytes)
        hashes = {split: hashlib.sha256() for split in SPLITS}
        token_counts: Counter[str] = Counter()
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
                # Only the packer can frame a document. A literal control marker
                # inside source code or prose must stay ordinary content.
                ids = chain((tokenizer.bos_token_id,), tokenizer.iter_encode(normal), (tokenizer.eos_token_id,))
                raw = encode_ids(ids, vocab_size, format_name=stream_format)
                streams[split].write(raw)
                hashes[split].update(raw)
                document_counts[split] += 1
                source_counts[split][dataset] += 1
                # Count the serialized IDs without materializing a second copy of the document.
                token_counts[split] += len(raw) // WIDTHS[stream_format]
        if any(not token_counts[split] for split in SPLITS):
            raise ValueError("Both train and validation must contain approved documents.")
        manifest = {
            "format": stream_format,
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
    parser.add_argument("--tokenizer-version", type=int, choices=TOKENIZER_VERSIONS, default=TOKENIZER_VERSION)
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--sample-bytes", type=int, default=8 * 1024 * 1024)
    args = parser.parse_args()
    manifest = prepare(args.input, args.out, args.vocab_size, args.sample_bytes,
                       tokenizer_version=args.tokenizer_version)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
