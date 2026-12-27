"""Prepare a local multilingual engineering mix. No remote requests or code execution."""
from __future__ import annotations

import argparse
import gettext
import gzip
import hashlib
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from medha_local_llm.prepare_1b import prepare

LOCALES = ("hi", "mr", "ja", "zh_CN", "ta", "ml", "ar")
CC0 = "https://creativecommons.org/publicdomain/zero/1.0/"


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def partition(key: str) -> str:
    bucket = int(digest(key)[:8], 16) % 20
    return "test" if bucket == 0 else "validation" if bucket == 1 else "train"


def papers(paths: list[Path]) -> Iterator[tuple[str, str, str, str, dict]]:
    for path in sorted(paths):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                meta = row["metadata"]
                if (meta.get("publisher_license") != "CC0-1.0"
                        or meta.get("publisher_license_url", "").replace("http://", "https://") != CC0
                        or not meta.get("license", "").endswith(CC0)):
                    continue
                key = "arxiv:" + re.sub(r"v\d+$", "", row["id"])
                yield key, key, row["text"], "papers-en", {
                    "underlying_license": "CC0-1.0", "url": meta["url"], "authors": meta["authors"],
                    "title": meta["title"], "shard": path.name,
                }


def translations(root: Path) -> Iterator[tuple[str, str, str, str, dict]]:
    # Keep all translations of one source in one partition. Never execute
    # scripts, lookup expressions or commands embedded in the catalog.
    for locale in LOCALES:
        path = root / locale / "LC_MESSAGES/gtk30.mo"
        with path.open("rb") as stream:
            catalog = gettext.GNUTranslations(stream)
        for key in sorted(k for k in catalog._catalog if isinstance(k, str) and k):
            message = catalog.gettext(key).strip()
            if len(message) < 12 or normalized(message) == normalized(key) or message.isascii():
                continue
            family = "gtk:" + digest(normalized(key.split("\x04")[-1]))
            yield family + ":" + locale, family, message, "gtk-" + locale, {
                "underlying_license": "GTK 3 Debian package notices",
                "attribution_text": "GTK Team and translators. See libgtk-3-common/copyright and catalog credits.",
            }


def code(root: Path) -> Iterator[tuple[str, str, str, str, dict]]:
    # Restrict this input to the project's own reviewed, non-test source modules.
    for path in sorted(root.rglob("*.py")):
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
            continue
        rel = path.relative_to(root)
        if any(part.startswith(("test", ".", "__")) for part in rel.parts):
            continue
        key = "code:" + rel.as_posix()
        yield key, key, path.read_text(encoding="utf-8"), "python", {
            "underlying_license": "Project-owned, internal training only", "module": rel.as_posix(),
        }


def build(output: Path, sources: list[Iterator]) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    seen_text, seen_ids = set(), set()
    counts = Counter()
    fingerprints = {}
    # Round-robin sources so the tokenizer sample is not just the first domain.
    active = list(sources)
    with (output / "mix.jsonl").open("x", encoding="utf-8") as stream:
        while active:
            for source in active.copy():
                entry = next(source, None)
                if entry is None:
                    active.remove(source)
                    continue
                record_id, family, text, group, info = entry
                signature = digest(normalized(text))
                if not text.strip() or record_id in seen_ids or signature in seen_text:
                    counts["dropped"] += 1
                    continue
                seen_text.add(signature)
                seen_ids.add(record_id)
                split = partition(family)
                counts[group + "/" + split] += 1
                row = {"schema_version": "1.0.0", "record_id": record_id, "dataset_split": split, "text": text,
                       "provenance": {**info, "duplicate_cluster_id": family, "source_dataset": group,
                                      "usage_status": "approved_with_attribution" if "attribution_text" in info else "approved"}}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (output / "mix.jsonl").open("rb") as stream:
        fingerprints["mix_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    summary = {"counts": dict(counts), **fingerprints}
    (output / "counts.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--papers", nargs="+", type=Path, required=True, help="Trusted Common Pile arXiv shards")
    parser.add_argument("--locales", type=Path, required=True, help="Trusted installed GTK 3 catalogs")
    parser.add_argument("--code", type=Path, required=True, help="Reviewed, authorized project source directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=8192)
    args = parser.parse_args()
    summary = build(args.out, [papers(args.papers), translations(args.locales), code(args.code)])
    print(json.dumps(summary), flush=True)
    manifest = prepare(args.out / "mix.jsonl", args.out / "streams", args.vocab_size, 24 * 1024 * 1024,
                       tokenizer_version=3)
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
