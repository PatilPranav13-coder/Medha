"""Read native pretraining token streams and widen v1 corpora without retokenizing."""
from __future__ import annotations

import argparse
import hashlib
import json
import stat
import sys
import tempfile
from array import array
from collections.abc import Iterable
from pathlib import Path
from typing import BinaryIO

from medha_local_llm.tokenizer import MAX_VOCAB_SIZE, ByteBPETokenizer

V1 = "medha-token-stream-i16le-v1"
V2 = "medha-token-stream-i32le-v2"
WIDTHS = {V1: 2, V2: 4}
_CODES = {V1: "h", V2: "i"}
_SPLITS = ("train", "validation")
_CHUNK_BYTES = 1024 * 1024


def _check_format(format_name: str, vocab_size: int) -> None:
    if not isinstance(format_name, str) or format_name not in WIDTHS:
        raise ValueError("Unsupported Medha token stream format.")
    limit = 32_768 if format_name == V1 else MAX_VOCAB_SIZE
    if type(vocab_size) is not int or not 1 <= vocab_size <= limit:
        raise ValueError(f"Expected a vocabulary of 1 to {limit} tokens for {format_name}.")
    if array(_CODES[format_name]).itemsize != WIDTHS[format_name]:
        raise ValueError("Host integer widths are incompatible with this token format.")


def _little_endian(values: array) -> bytes:
    if sys.byteorder != "little":
        values.byteswap()
    return values.tobytes()


def encode_ids(ids: Iterable[int], vocab_size: int, *, format_name: str = V2) -> bytes:
    """Serialize one record, rejecting out-of-range IDs before any narrowing cast."""
    _check_format(format_name, vocab_size)
    values = array(_CODES[format_name])
    for token in ids:
        if type(token) is not int or not 0 <= token < vocab_size:
            raise ValueError("Token ID outside the declared vocabulary.")
        values.append(token)
    return _little_endian(values)


def _plain_path(path: Path) -> None:
    # Windows junctions, like symlinks, can redirect a corpus read or publication.
    for part in (path, *path.parents):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if (stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError("Corpus paths must be non-symlink paths without junctions.")


def _file(root: Path, name: str) -> Path:
    path = root / name
    _plain_path(path)
    if not path.is_file():
        raise ValueError(f"Expected a regular file for {name}.")
    return path


def _object(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in corpus metadata.")
    return result


def _invalid_number(_: str) -> None:
    raise ValueError("Non-finite number in corpus metadata.")


def _metadata(path: Path) -> tuple[dict, bytes]:
    # Metadata scales with the vocabulary and source inventory, not token count.
    with path.open("rb") as handle:
        data = handle.read(16 * 1024 * 1024 + 1)
    if len(data) > 16 * 1024 * 1024:
        raise ValueError("Corpus metadata exceeds 16 MiB.")
    try:
        value = json.loads(data.decode("utf-8"), object_pairs_hook=_object, parse_constant=_invalid_number)
    except RecursionError as exc:
        raise ValueError("Excessively nested corpus metadata.") from exc
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object for corpus metadata.")
    return value, data


def _header(root: Path, sequence: int) -> tuple[ByteBPETokenizer, dict, str, bytes]:
    if type(sequence) is not int or sequence < 0:
        raise ValueError("Expected a nonnegative sequence length.")
    manifest, raw = _metadata(_file(root, "manifest.json"))
    version = manifest.get("format")
    _check_format(version, manifest.get("vocab_size"))
    state, original = _metadata(_file(root, "tokenizer.json"))
    if hashlib.sha256(original).hexdigest() != manifest.get("tokenizer_sha256"):
        raise ValueError("Tokenizer digest differs from manifest.")
    tokenizer = ByteBPETokenizer.from_state(state)
    if tokenizer.vocab_size != manifest["vocab_size"]:
        raise ValueError("Tokenizer vocabulary differs from manifest.")
    splits = manifest.get("splits")
    if not isinstance(splits, dict) or set(splits) != set(_SPLITS):
        raise ValueError("Expected exactly train and validation streams.")
    for split, spec in splits.items():
        if not isinstance(spec, dict):
            raise ValueError("Invalid split metadata.")
        count, docs = spec.get("tokens"), spec.get("documents")
        digest, sources = spec.get("sha256"), spec.get("document_sources")
        path = _file(root, split + ".bin")
        if type(count) is not int or count <= sequence or path.stat().st_size != count * WIDTHS[version]:
            raise ValueError(f"{split} size is invalid or too short for the requested context.")
        if (type(docs) is not int or not 1 <= docs <= count // 3 or not isinstance(sources, dict)
                or any(not key.strip() or type(n) is not int or n < 1 for key, n in sources.items())
                or sum(sources.values()) != docs):
            raise ValueError(f"Invalid {split} document counts.")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"Invalid {split} token digest.")
    return tokenizer, manifest, hashlib.sha256(raw).hexdigest(), original


def _scan(root: Path, split: str, manifest: dict, tokenizer: ByteBPETokenizer,
          output: BinaryIO | None = None) -> str:
    """Check and optionally widen exactly the bytes read, even across chunk boundaries."""
    spec = manifest["splits"][split]
    version = manifest["format"]
    digest, widened = hashlib.sha256(), hashlib.sha256()
    first_control = min(tokenizer.special_token_ids.values())
    bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id
    documents = 0
    # -1 expects BOS, 0 expects the first ordinary token, 1 permits EOS.
    state = -1
    malformed = False
    with _file(root, split + ".bin").open("rb") as stream:
        remaining = spec["tokens"] * WIDTHS[version]
        while remaining:
            raw = stream.read(min(_CHUNK_BYTES, remaining))
            if not raw or len(raw) % WIDTHS[version]:
                raise ValueError(f"{split} size changed during validation.")
            remaining -= len(raw)
            digest.update(raw)
            if malformed:
                continue  # Report digest failure first when the underlying file changed.
            ids = array(_CODES[version])
            ids.frombytes(raw)
            if sys.byteorder != "little":
                ids.byteswap()
            for token in ids:
                if 0 <= token < first_control and state >= 0:
                    state = 1
                elif state == -1 and token == bos:
                    state = 0
                elif state == 1 and token == eos:
                    documents += 1
                    state = -1
                else:
                    malformed = True
                    break
            if output is not None:
                block = _little_endian(array(_CODES[V2], ids))
                output.write(block)
                widened.update(block)
        if stream.read(1):
            raise ValueError(f"{split} size changed during validation.")
    if digest.hexdigest() != spec["sha256"]:
        raise ValueError(f"{split} token digest differs from manifest.")
    if malformed or state != -1 or documents != spec["documents"]:
        raise ValueError(f"Invalid {split} token ID, document boundary or document count.")
    return widened.hexdigest()


def validate_corpus(root: Path, sequence: int = 0, *,
                    verify_token_files: bool = True) -> tuple[ByteBPETokenizer, dict, str]:
    """Keep the raw manifest fingerprint for checkpoint compatibility.

    Only skip the full scan on sibling ranks sharing files with a verifying rank.
    """
    if type(verify_token_files) is not bool:
        raise ValueError("Expected a boolean verification setting.")
    tokenizer, manifest, fingerprint, _ = _header(root, sequence)
    if verify_token_files:
        for split in _SPLITS:
            _scan(root, split, manifest, tokenizer)
    return tokenizer, manifest, fingerprint


def migrate(source: Path, out: Path) -> dict:
    """Publish a new i32le corpus only after both i16le streams pass validation."""
    _plain_path(out)
    if out.exists() or out.resolve().is_relative_to(source.resolve()):
        raise ValueError("Output must be a new directory outside the input corpus.")
    tokenizer, manifest, fingerprint, original = _header(source, 0)
    if manifest["format"] != V1:
        raise ValueError("Migration requires a v1 token stream.")
    _check_format(V2, tokenizer.vocab_size)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        built = Path(temp) / "data"
        built.mkdir()
        (built / "tokenizer.json").write_bytes(original)
        for split in _SPLITS:
            with (built / (split + ".bin")).open("xb") as target:
                digest = _scan(source, split, manifest, tokenizer, target)
            manifest["splits"][split]["sha256"] = digest
        manifest["format"] = V2
        manifest["migrated_from_manifest_sha256"] = fingerprint
        (built / "manifest.json").write_bytes((json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode())
        if out.exists() or out.is_symlink():
            raise ValueError("Output already exists.")
        built.rename(out)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Verified v1 corpus directory")
    parser.add_argument("--out", type=Path, required=True, help="New v2 corpus directory")
    args = parser.parse_args()
    try:
        report = migrate(args.input, args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
