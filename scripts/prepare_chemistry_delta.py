"""Export only pinned chemistry papers as portable Medha pretraining JSONL."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import tempfile
from collections import Counter
from itertools import groupby
from pathlib import Path

from datasets.chemistry_papers import arxiv
from datasets.multidisciplinary_papers import derivations, equations
from datasets.multidisciplinary_papers.prepare import replay
from evals.research_comparison.protocol import new_directory
from medha_local_llm.package_science_data import HoldoutIndex, reject_credentials
from medha_local_llm.science_corpus import build
from scripts.prepare_scientific_release import combine

LOCKS = Path(__file__).resolve().parents[1]/"datasets/chemistry_papers"
ASSET = "medha-chemistry-v1.jsonl.gz"


def export(pmc: Path, preprints: Path, holdouts: list[Path], out: Path) -> dict:
    audit = HoldoutIndex(holdouts)
    with new_directory(out) as stage, tempfile.TemporaryDirectory(dir=stage) as scratch:
        tmp = Path(scratch)
        sources = combine([pmc, preprints], tmp/"inputs")
        card = build(sources, sources.parent, tmp/"records", variants=0)
        specs = {r["id"]:r for r in json.loads(sources.read_bytes())["sources"]}
        counts = {"train":Counter(), "validation":Counter()}
        raw = tmp/"records/corpus.jsonl"
        with raw.open("rb") as stream, (stage/ASSET).open("xb") as dest, \
                gzip.GzipFile(filename="", fileobj=dest, mode="wb", mtime=0, compresslevel=9) as compressed:
            def checked_lines():
                for line in stream:
                    reject_credentials(line)
                    row = json.loads(line)
                    compressed.write(line)
                    yield row

            for source_id, group in groupby(checked_lines(), key=lambda r:r["provenance"]["source_dataset"]):
                spec = specs.pop(source_id)
                texts = []
                last_words = []
                for record in group:
                    text = record["text"]
                    last_words = audit.check(text, last_words, spec["family"])
                    texts.append(text)
                steps, digest = derivations.inventory(texts)
                spans = sum(map(equations.math_count, texts))
                relations = sum(map(equations.relation_count, texts))
                if (steps, digest, spans, relations) != (spec["derivation_count"], spec["derivation_sha256"],
                                                        spec["math_span_count"], spec["equation_count"]):
                    raise ValueError(f"Equation or derivation inventory changed for {source_id}")
                counts[spec["split"]].update(papers=1, records=len(texts), math_spans=spans,
                                             relations=relations, derivations=steps)
        if specs:
            raise ValueError("Missing source records")
        with (stage/ASSET).open("rb") as f:
            archive_hash = hashlib.file_digest(f, "sha256").hexdigest()
        receipt = {"version":1, "asset":ASSET, "sha256":archive_hash, "jsonl_sha256":card["corpus_sha256"],
                   "splits":counts, "holdout_cases":audit.cases, "holdout_families":len(audit.families)}
        (stage/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pmc-cache", type=Path, required=True)
    parser.add_argument("--arxiv-shards", type=Path, help="Existing full or filtered local Common Pile shards")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--holdout", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.offline and not args.arxiv_shards:
        parser.error("--offline requires --arxiv-shards")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as directory:
        root = Path(directory)
        replay(LOCKS/"pmc.lock.json", args.pmc_cache, root/"pmc", args.offline)
        arxiv.replay(LOCKS/"arxiv.lock.json", args.arxiv_shards, root/"preprints")
        print(json.dumps(export(root/"pmc", root/"preprints", args.holdout, args.out), indent=2))
