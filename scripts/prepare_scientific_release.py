"""Build one trainable native data archive from locally verified scientific sources."""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from medha_local_llm.package_science_data import package
from medha_local_llm.prepare_1b import prepare
from medha_local_llm.science_corpus import build, reviewed_sources, source_path


def combine(roots: list[Path], target: Path) -> Path:
    target.mkdir()
    rows = []
    paper_dois: set[str] = set()
    for root in roots:
        manifest = root / "sources.json"
        verified = reviewed_sources(manifest)
        entries = {row["id"]: row for row in json.loads(manifest.read_bytes())["sources"]}
        for source in verified:
            # Separate source locks can name the same article under different archive IDs.
            entry = entries[source.id]
            if "doi" in entry:
                doi = entry["doi"].casefold()
                if doi in paper_dois:
                    raise ValueError(f"Repeated paper DOI across the cumulative sources: {doi}")
                paper_dois.add(doi)
            # Use the validated identifier for the new file. Each source directory
            # retains its own path boundary until its files have passed the audit.
            name = source.id + ".txt"
            with source_path(root, source.path).open("rb") as src, (target / name).open("xb") as dst:
                shutil.copyfileobj(src, dst)
            rows.append(dict(entry, path=name))
    output = target / "sources.json"
    output.write_bytes((json.dumps({"version": 1, "sources": sorted(rows, key=lambda r: r["id"])},
                                   ensure_ascii=False, indent=2) + "\n").encode())
    return output


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, action="append", required=True,
                     help="Directory with reviewed sources.json and local text; repeat for additional collections")
    cli.add_argument("--holdout", type=Path, action="append", required=True,
                     help="Private or public case JSONL to check for leakage; never included in the archive")
    cli.add_argument("--out", type=Path, required=True, help="Previously unused release directory")
    cli.add_argument("--sample-bytes", type=int, default=64 * 1024 * 1024)
    cli.add_argument("--min-merge-frequency", type=int, default=2)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Choose a new output directory.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=args.out.parent) as scratch:
            temporary = Path(scratch)
            sources = combine(args.source, temporary / "inputs")
            release = temporary / "release"
            release.mkdir()
            corpus = temporary / "records"
            card = build(sources, sources.parent, corpus)
            jsonl = corpus / "corpus.jsonl"
            print(f"Audited {sum(card['documents'].values())} documents. Learning native token merges.", flush=True)
            data = release / "data"
            prepare(jsonl, data, 32768, args.sample_bytes, args.min_merge_frequency)
            out = release / "medha-science-data.tar.gz"
            receipt = package(data, jsonl, corpus / "manifest.json", sources, args.holdout, out)
            receipt["tokenizer_sample_max_bytes"] = args.sample_bytes
            receipt["min_merge_frequency"] = args.min_merge_frequency
            (release / "receipt.json").write_bytes((json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode())
            shutil.copyfile(corpus / "manifest.json", release / "corpus-manifest.json")
            release.rename(args.out)
        print(json.dumps(receipt, sort_keys=True))
    except (ValueError, OSError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
