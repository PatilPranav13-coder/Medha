"""Verify training records against model inputs and publish a reproducible cloud archive."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import sys
import tarfile
import tempfile
import unicodedata
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO
from urllib.parse import parse_qsl, urlsplit

from evals.research_comparison.protocol import load_cases
from medha_local_llm.prepare_1b import normalize
from medha_local_llm.science_corpus import SPLITS, VERSION, WORDS, Source, digest, json_line, reviewed_sources
from medha_local_llm.tokenizer import ByteBPETokenizer, _PRETOKEN
from scripts.secret_scan import PATTERNS


def words(value: str) -> list[str]:
    return WORDS.findall(unicodedata.normalize("NFKC", value).casefold())


def reject_credentials(raw: bytes) -> None:
    if any(pattern.search(raw) for pattern in PATTERNS) or b"PRIVATE KEY-----" in raw:
        raise ValueError("A recognized credential pattern occurred in a proposed bundle record.")


class HoldoutIndex:
    """Persist only aggregate audit counts; private strings stay in this process."""

    def __init__(self, files: Iterable[Path]) -> None:
        self.families: set[str] = set()
        self.cases = 0
        self.fingerprints = []
        self.prefixes: dict[str, set[int]] = defaultdict(set)
        self.spans: set[tuple[str, ...]] = set()
        self.exact_fields: set[tuple[str, ...]] = set()
        for path in files:
            cases = load_cases(path)
            self.fingerprints.append(digest(json_line(cases)))
            for case in cases:
                self.cases += 1
                self.families.add(case["family"].casefold())
                prompt = re.sub(r" Cite the exhibits as \[E1\] and \[E2\] where used\.(?: End with one line in "
                                r"the form RESULT: <number> [^.]+\.)?$", "", case["prompt"])
                fields = [prompt, case["reference_answer"],
                          *(item["text"].removeprefix("Synthetic study exhibit. ") for item in case["evidence"])]
                for field in fields:
                    tokens = tuple(words(field))
                    if not tokens:
                        continue
                    self.exact_fields.add(tokens)
                    # Short isolated phrases such as "uncertainty is unknown" occur
                    # naturally. Check them on full-record equality, never as snippets.
                    n = min(len(tokens), 12)
                    if n >= 4:
                        for start in range(len(tokens) - n + 1):
                            span = tokens[start:start + n]
                            self.spans.add(span)
                            self.prefixes[span[0]].add(n)
        if not self.cases:
            raise ValueError("Provide a nonempty head-to-head holdout for the leakage audit.")

    def check(self, text: str, prior: list[str], family: str) -> list[str]:
        current = words(text)
        if family.casefold() in self.families or tuple(current) in self.exact_fields:
            raise ValueError("Training/validation contains a held-out family or field.")
        combined = prior + current
        for i, token in enumerate(combined):
            for width in self.prefixes.get(token, ()):
                if tuple(combined[i:i + width]) in self.spans:
                    raise ValueError("Held-out prompt, exhibit or reference text occurs in the corpus.")
        return combined[-11:]


def attribution_files(attribution: Path, sources: Path) -> tuple[dict, dict, dict]:
    card = json.loads(attribution.read_bytes())
    if card["format"] != VERSION:
        raise ValueError("Expected the native scientific corpus attribution manifest.")
    published = {s.id: asdict(s) for s in reviewed_sources(sources)}
    raw = json.loads(sources.read_bytes())["sources"]
    if len(raw) != len(published):
        raise ValueError("Duplicate publisher source IDs.")
    # Project only known fields. Extra operator notes and local/private data
    # in the source manifest must never be copied into a cloud payload.
    source_fields = tuple(Source.__dataclass_fields__)
    audited = {}
    for spec in card["sources"]:
        key = spec["id"]
        if key in audited or spec["split"] not in SPLITS or not spec["attribution"]:
            raise ValueError("Invalid or duplicate source in attribution manifest.")
        common = {k: spec[k] for k in source_fields}
        if spec["synthetic"] is True:
            if not key.startswith("medha-worked-") or common["source_url"] is not None:
                raise ValueError("Invalid original worked-example source identity.")
        elif spec["synthetic"] is not False or published.get(key) != common:
            raise ValueError("Corpus attribution differs from the reviewed publisher manifest.")
        audited[key] = {**common, **{k: spec[k] for k in ("synthetic", "documents", "characters")}}
    if set(published) != {key for key, value in audited.items() if not value["synthetic"]}:
        raise ValueError("Publisher attributions are missing from the corpus.")
    clean_card = {k: card[k] for k in ("format", "documents", "corpus_sha256", "worked_variants_per_family")}
    clean_card["sources"] = [audited[key] for key in sorted(audited)]
    by_id = {r["id"]: r for r in raw}
    public_rows = []
    for key in sorted(published):
        row = dict(published[key], approved_for_training=True)
        for field in ("source_url", "license_url"):
            keys = {k.casefold() for k, _ in parse_qsl(urlsplit(row[field]).query)}
            if keys & {"token", "access_token", "sig", "api_key", "apikey", "x-amz-credential", "x-amz-signature"}:
                raise ValueError("Use a public publisher reference without credentials in the query.")
        original = by_id[key]
        if "discipline" in original:
            if original["discipline"] not in {"physics", "chemistry", "materials", "engineering"}:
                raise ValueError("Unknown paper discipline.")
            row["discipline"] = original["discipline"]
        if "equation_count" in original:
            count = original["equation_count"]
            spans = original.get("math_span_count")
            if type(count) is not int or count < 1 or type(spans) is not int or spans < count:
                raise ValueError("Invalid equation count.")
            row["equation_count"] = count
            row["math_span_count"] = spans
        if "derivation_count" in original:
            count = original["derivation_count"]
            fingerprint = original.get("derivation_sha256", "")
            if (type(count) is not int or count < 1 or 2*count > row.get("equation_count",0)
                    or not isinstance(fingerprint,str) or not re.fullmatch("[a-f0-9]{64}",fingerprint)):
                raise ValueError("Invalid derivation inventory.")
            row.update(derivation_count=count, derivation_sha256=fingerprint)
        if "xml_sha256" in original:
            xml = urlsplit(original["xml_url"])
            if (not re.fullmatch("[0-9a-f]{64}", original["xml_sha256"]) or xml.scheme != "https"
                    or not xml.hostname or xml.username or xml.password or xml.query or xml.fragment):
                raise ValueError("Invalid publisher XML provenance.")
            row.update(xml_url=original["xml_url"], xml_sha256=original["xml_sha256"])
        if "doi" in original:
            if not re.fullmatch(r"10\.\d{4,9}/[^\s]+", original["doi"]):
                raise ValueError("Invalid publisher DOI.")
            row["doi"] = original["doi"]
        if "authors" in original:
            if not isinstance(original["authors"], list) or not all(isinstance(a, str) for a in original["authors"]):
                raise ValueError("Invalid publisher author list.")
            row["authors"] = original["authors"]
        public_rows.append(row)
    clean_publishers = {"version": 1, "sources": public_rows}
    return audited, clean_card, clean_publishers


def audit_records(corpus: Path, card: dict, sources: dict, manifest: dict, tokenizer: ByteBPETokenizer,
                  holdouts: HoldoutIndex) -> None:
    ids = {split: Counter() for split in SPLITS}
    streams = {split: hashlib.sha256() for split in SPLITS}
    characters: Counter[str] = Counter()
    last_words: dict[str, list[str]] = {}
    corpus_hash = hashlib.sha256()
    # The native encoder merges only within lexical pieces. Memoizing repeated
    # words reproduces the same stream while keeping the check practical on CPU.
    encode_piece = lru_cache(maxsize=65536)(tokenizer._encode_piece)
    with corpus.open("rb") as stream:
        for line in stream:
            corpus_hash.update(line)
            reject_credentials(line)
            row = json.loads(line)
            body, split, origin = row["text"], row["dataset_split"], row["provenance"]
            key = origin["source_dataset"]
            spec = sources.get(key)
            if (spec is None or split != spec["split"] or row["domain_tags"] != [spec["family"]]
                    or origin["source_revision"] != spec["sha256"]
                    or origin["underlying_license"] != spec["license"] or origin["attribution_text"] != spec["attribution"]
                    or origin["source_url"] != spec["source_url"] or origin["duplicate_cluster_id"] != spec["family"]
                    or origin["usage_status"] != ("approved" if spec["synthetic"] else "approved_with_attribution")
                    or origin["content_sha256"] != digest(body.encode())):
                raise ValueError("Record provenance or content hash differs from its source receipt.")
            last_words[key] = holdouts.check(body, last_words.get(key, []), spec["family"])
            ids[split][key] += 1
            if row["record_id"] != f"{key}/{ids[split][key]:06d}":
                raise ValueError("Unexpected native record identity or order.")
            characters[key] += len(body)
            packed = array("h", [tokenizer.bos_token_id])
            for piece in _PRETOKEN.findall(normalize(body)):
                packed.extend(encode_piece(piece))
            packed.append(tokenizer.eos_token_id)
            if sys.byteorder != "little":
                packed.byteswap()
            streams[split].update(packed)
    if corpus_hash.hexdigest() != card["corpus_sha256"]:
        raise ValueError("Corpus JSONL does not match the attribution manifest digest.")
    for key, spec in sources.items():
        if ids[spec["split"]][key] != spec["documents"] or characters[key] != spec["characters"]:
            raise ValueError("Source document or character count differs from attribution.")
    for split, counts in ids.items():
        spec = manifest["splits"][split]
        if (dict(counts) != spec["document_sources"] or sum(counts.values()) != spec["documents"]
                or sum(counts.values()) != card["documents"][split] or streams[split].hexdigest() != spec["sha256"]):
            raise ValueError(f"Prepared {split} stream differs from the audited corpus.")


class DigestReader:
    """Hash precisely the bytes consumed by the tar writer."""

    def __init__(self, stream: BinaryIO) -> None:
        self.stream = stream
        self.hash = hashlib.sha256()

    def read(self, size: int) -> bytes:
        data = self.stream.read(size)
        self.hash.update(data)
        return data


def member(tar: tarfile.TarFile, name: str, stream: BinaryIO, size: int, expected: str) -> None:
    info = tarfile.TarInfo(name)
    info.size, info.mode = size, 0o644
    reader = DigestReader(stream)
    tar.addfile(info, reader)
    if reader.hash.hexdigest() != expected or stream.read(1):
        raise ValueError(f"Actual bytes differ from the expected size or SHA-256 for {name}.")


def package(data: Path, corpus: Path, attribution: Path, sources: Path, holdout: list[Path], out: Path,
            *, required_vocab: int = 32768, sequence: int = 4096) -> dict:
    if out.exists() or out.is_symlink():
        raise ValueError("Choose a new archive path.")
    prepared = (data / "manifest.json").read_bytes()
    manifest = json.loads(prepared)
    if (set(manifest) != {"format", "vocab_size", "tokenizer_sha256", "splits"}
            or manifest["format"] != "medha-token-stream-i16le-v1" or manifest["vocab_size"] != required_vocab
            or set(manifest["splits"]) != SPLITS):
        raise ValueError("Unexpected native corpus format, vocabulary or splits.")
    tok_bytes = (data / "tokenizer.json").read_bytes()
    state = json.loads(tok_bytes)
    if set(state) != {"version", "merges"} or digest(tok_bytes) != manifest["tokenizer_sha256"]:
        raise ValueError("Unexpected tokenizer format or SHA-256.")
    tokenizer = ByteBPETokenizer.from_state(state)
    if tokenizer.vocab_size != required_vocab:
        raise ValueError("The tokenizer vocabulary must match the target model.")
    for split, spec in manifest["splits"].items():
        if (set(spec) != {"tokens", "documents", "document_sources", "sha256"}
                or type(spec["tokens"]) is not int or spec["tokens"] <= sequence):
            raise ValueError(f"The prepared {split} stream must exceed the target context.")
    attribution_by_source, card, publishers = attribution_files(attribution, sources)
    private = HoldoutIndex(holdout)
    for spec in attribution_by_source.values():
        private.check(spec["title"], [], spec["family"])
        private.check(spec["attribution"], [], spec["family"])
    audit_records(corpus, card, attribution_by_source, manifest, tokenizer, private)
    files = {"attribution/corpus.json": json_line(card), "attribution/sources.json": json_line(publishers),
             "data/manifest.json": prepared, "data/tokenizer.json": tok_bytes}
    hashes = {k: digest(v) for k, v in files.items()}
    hashes.update({f"data/{s}.bin": manifest["splits"][s]["sha256"] for s in SPLITS})
    metadata = {"format": "medha-native-science-bundle-v1", "vocab_size": tokenizer.vocab_size,
                "files_sha256": hashes, "documents": card["documents"], "context": sequence,
                "tokens": {s: manifest["splits"][s]["tokens"] for s in sorted(SPLITS)},
                "audited_cases": private.cases, "audited_families": len(private.families),
                "leakage_policy": "family and case-field equality; 12-word overlaps; complete fields of 4–11 words"}
    files["bundle.json"] = json_line(metadata)
    for value in files.values():
        reject_credentials(value)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pending = Path(temp) / "bundle"
        with pending.open("xb") as dest, gzip.GzipFile(fileobj=dest, filename="", mode="wb", mtime=0,
                                                       compresslevel=6) as gz, \
                tarfile.open(fileobj=gz, mode="w|", format=tarfile.USTAR_FORMAT) as tar:
            for name in sorted({*files, "data/train.bin", "data/validation.bin"}):
                if name in files:
                    value = files[name]
                    member(tar, name, io.BytesIO(value), len(value), digest(value))
                else:
                    split = Path(name).stem
                    with (data / f"{split}.bin").open("rb") as stream:
                        member(tar, name, stream, 2 * metadata["tokens"][split], hashes[name])
        with pending.open("rb") as stream:
            archive_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        size = pending.stat().st_size
        # An exclusive link publishes finished bytes and fails if a concurrent run won.
        os.link(pending, out)
    return {**metadata, "archive_sha256": archive_hash, "archive_bytes": size,
            "audited_case_sets_canonical_sha256": sorted(private.fingerprints)}


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    for argument in ("data", "corpus", "attribution", "sources", "out"):
        cli.add_argument("--" + argument, required=True, type=Path)
    cli.add_argument("--holdout", type=Path, action="append", required=True, help="Repeat for each case JSONL")
    try:
        receipt = package(**vars(cli.parse_args()))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        cli.error(str(exc))
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
