"""Fit byte BPE from an explicit list of local UTF-8 files. No network or model."""
from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .tokenizer import (
    TOKENIZER_VERSION, TOKENIZER_VERSIONS, ByteBPETokenizer, learn_bpe, pretokenize, validate_training_options,
)


# Explicit manifest weights always override a preset. Count changes happen
# only at the corpus boundary, keeping the BPE ranking rules identical.
MULTILINGUAL = "multilingual-v2"
BALANCE_PRESETS = {
    "uniform": {},
    "ja-zh-code": {"ja": 3, "zh": 3, "python": 2},
    MULTILINGUAL: {"ml": 3, "ta": 3, "ar": 3, "ja": 4, "zh": 5, "python": 3},
}


def add_balance_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tokenizer-balance", default="uniform", choices=BALANCE_PRESETS,
                        help="File weighting profile. multilingual-v2 also selects shortest encoding for new v2 vocabularies.")


@dataclass(frozen=True)
class Document:
    language: str
    text: str
    weight: int
    source: Path


@dataclass
class Corpus:
    training: list[Document]
    heldout: list[Document]
    training_sha256: str
    heldout_sha256: str = ""
    shortest: bool = False
    unicode_v2: bool = False

    def fit(self, size: int, *, version: int = TOKENIZER_VERSION, min_frequency: int = 2) -> ByteBPETokenizer:
        """Integer weights reproduce whole-file repetition without copying the text."""
        tagged = self.unicode_v2 or (version == 2 and self.shortest)
        if size == validate_training_options(size, version, min_frequency, shortest=self.shortest):
            return ByteBPETokenizer(version=version, shortest=self.shortest, unicode_v2=self.unicode_v2)
        pieces: Counter[str] = Counter()
        for doc in self.training:
            words = pretokenize(doc.text, version=version, unicode_v2=tagged)
            if doc.weight == 1:
                pieces.update(words)
            else:
                for word, count in Counter(words).items():
                    pieces[word] += count * doc.weight
        return learn_bpe(pieces, size, min_frequency, version=version, shortest=self.shortest, unicode_v2=self.unicode_v2)


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate language or manifest field.")
    return result


def load_corpus(path: Path, *, require_heldout: bool = False, balance: str = "uniform") -> Corpus:
    """Snapshot files before fitting. Hash canonical copies but tokenize original bytes."""
    if balance not in BALANCE_PRESETS:
        raise ValueError("Unknown tokenizer balance preset.")
    manifest = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError("Expected a nonempty object keyed by language.")
    seen: set[bytes] = set()
    training, heldout = [], []
    digest = hashlib.sha256()
    test_digest = hashlib.sha256()
    for language, entry in manifest.items():
        if (not language.strip() or not isinstance(entry, dict)
                or entry.keys() - {"train", "heldout", "weight"}):
            raise ValueError("Each language needs train or heldout files and an optional training weight.")
        if "train" not in entry and set(entry) != {"heldout"}:
            raise ValueError("Evaluation-only groups must contain only heldout files.")
        # Support language tags such as ja-JP, zh_CN and zh-Hant.
        code = language.strip().lower().replace("_", "-").split("-", 1)[0]
        weight = entry.get("weight", BALANCE_PRESETS[balance].get(code, 1))
        if type(weight) is not int or weight < 1:
            raise ValueError("Language weight must be a positive integer.")
        for split in ("train", "heldout"):
            if split == "train" and split not in entry:
                continue
            if split == "heldout" and not require_heldout and split not in entry:
                continue
            files = entry.get(split)
            if not isinstance(files, list) or not files:
                raise ValueError(f"Each language needs a nonempty {split} file list.")
            for filename in files:
                if not isinstance(filename, str) or not filename.strip():
                    raise ValueError("Expected a local filename.")
                source = path.parent / filename
                if not source.is_file():
                    raise ValueError(f"Expected a regular local {split} file.")
                raw = source.read_bytes()
                text = raw.decode("utf-8")
                if not text.strip():
                    raise ValueError("Corpus files must include non-whitespace content.")
                canonical = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n")).strip()
                fingerprint = hashlib.sha256(canonical.encode()).digest()
                if fingerprint in seen:
                    raise ValueError("Duplicate corpus content within or across train and heldout files.")
                seen.add(fingerprint)
                if split == "train":
                    training.append(Document(language, text, weight, source.resolve()))
                    digest.update(json.dumps([language, weight, hashlib.sha256(raw).hexdigest()]).encode())
                else:
                    heldout.append(Document(language, text, 1, source.resolve()))
                    test_digest.update(json.dumps([language, hashlib.sha256(raw).hexdigest()]).encode())
    if not training:
        raise ValueError("At least one training file is required.")
    return Corpus(training, heldout, digest.hexdigest(), test_digest.hexdigest(), shortest=balance == MULTILINGUAL)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--tokenizer-version", type=int, choices=TOKENIZER_VERSIONS, default=TOKENIZER_VERSION)
    add_balance_argument(parser)
    args = parser.parse_args(argv)
    corpus = load_corpus(args.manifest, balance=args.tokenizer_balance)
    tokenizer = corpus.fit(args.vocab_size, version=args.tokenizer_version, min_frequency=args.min_frequency)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(tokenizer.state(), stream, separators=(",", ":"))
    print(json.dumps({"version": tokenizer.version, "profile": args.tokenizer_balance, "requested": args.vocab_size,
                      "actual": tokenizer.vocab_size, "training_sha256": corpus.training_sha256}))


if __name__ == "__main__":
    main()
