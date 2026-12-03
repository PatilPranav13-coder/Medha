"""Replay equation-bearing chemistry passages from pinned Common Pile arXiv text."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import tempfile
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import groupby
from pathlib import Path

from datasets.multidisciplinary_papers import derivations as d
from datasets.multidisciplinary_papers import equations as eq
from datasets.scientific_papers.fetch import LICENSE, sha

ARXIV_ID = re.compile(r"[0-9]{4}\.[0-9]{4,5}")
SHARD = re.compile(r"[0-9]{5}_arxiv-papers\.jsonl\.gz")
FORMULA = re.compile(r"\$\$(.+?)\$\$|(?<!\\)\$([^$]+?)(?<!\\)\$|"
                     r"\\begin\{equation\*?\}(.+?)\\end\{equation\*?\}", re.DOTALL)
BOUNDARY = re.compile(r"^(?:#{1,6}\s|>|\||!\[|```|(?:fig(?:ure)?|table)\.?\s*\d)", re.I)
END = re.compile(r"^#{1,6}\s*(?:(?:\d+|[IVX]+)[.\\: ]+)?(?:references|bibliography|acknowledg\w*)\b", re.I)
UNSUPPORTED = re.compile(r"⟦|⟧|@|https?://|\]\(|<[/!A-Za-z]|\\(?:input|include|usepackage|write|read|"
                         r"newcommand|def|href|url|catcode|special|openout|includegraphics)\b")
NOTICE = ("Selected sections of Common Pile's converted arXiv text. Spacing normalized. "
          "Supported author mathematics and linked transitions marked in place. "
          "Unsupported blocks, figures, tables and bibliography omitted.")


def render(paragraph: str) -> str | None:
    """Keep one unambiguous inert representation, without guessing missing math."""
    if len(paragraph) > 12000 or UNSUPPORTED.search(paragraph):
        return None
    pieces = []
    end = 0
    for m in FORMULA.finditer(paragraph):
        prose = paragraph[end:m.start()]
        if "$" in prose or r"\begin" in prose or r"\end" in prose:
            return None
        value = " ".join(next(g for g in m.groups() if g is not None).split())
        if len(value) > eq.MAX_FORMULA or not value:
            return None
        # Adjacent displaystyle fragments can be pieces of one equation. Dropping the
        # entire block avoids counting an isolated equals sign as a complete relation.
        if not prose.strip() and pieces:
            return None
        if re.search(r"^[^a-zA-Z0-9]*[=<>][^a-zA-Z0-9]*$", value.replace(r"\displaystyle", "")):
            return None
        pieces.extend((prose, eq.OPEN, value, eq.CLOSE))
        end = m.end()
    tail = paragraph[end:]
    if "$" in tail or r"\begin" in tail or r"\end" in tail:
        return None
    return " ".join(("".join(pieces) + tail).split())


def sections(text: str) -> Iterator[list[str]]:
    """Never bridge a heading, excluded block, unsupported math or end matter."""
    group = []
    for para in re.split(r"\n[ \t]*\n", text.replace("\r\n", "\n").strip()):
        para = para.strip()
        if END.match(para):
            break
        value = None if BOUNDARY.match(para) else render(para)
        if value:
            group.append(value)
        else:
            yield group
            group = []
    yield group


def extract(row: dict, pin: dict) -> tuple[bytes, dict]:
    metadata = row["metadata"]
    key = pin["arxiv_id"]
    if (not ARXIV_ID.fullmatch(key) or row["id"] != key or row.get("source") != "arxiv-papers"
            or pin["source_url"] != "https://arxiv.org/abs/" + key
            or pin["license_url"] != LICENSE or pin["split"] not in {"train", "validation"}
            or metadata.get("license", "").strip() != "Creative Commons - Attribution - " + LICENSE
            or ("publisher_license" in metadata and metadata["publisher_license"] != "CC-BY-4.0")
            or ("publisher_license_url" in metadata and
                metadata["publisher_license_url"].replace("http://","https://") != LICENSE)):
        raise ValueError("Unexpected source identity, split or article licence")
    title, authors = pin["title"], pin["authors"]
    if not authors.strip() or not title.strip() or sha(row["text"].encode()) != pin["text_sha256"]:
        raise ValueError("Missing attribution or changed source text")
    kept = []
    for group in sections(row["text"]):
        blocks = list(d.annotate(group))
        if any(d.OPEN in block for block in blocks):
            kept.extend(blocks)
    count, passage_hash = d.inventory(kept)
    if not count:
        raise ValueError("No intact equation transition in selected sections")
    data = ("\n\n".join([title, *kept]) + "\n").encode()
    source = "arxiv-" + key.replace(".", "-")
    spec = dict(id=source, family=source, path=source+".txt", title=title, authors=[authors],
                source_url=pin["source_url"], license="CC-BY-4.0", license_url=LICENSE,
                discipline="chemistry", split=pin["split"], sha256=sha(data), approved_for_training=True,
                attribution=f"{authors}. {title}. {pin['source_url']}. CC BY 4.0 ({LICENSE}). {NOTICE}",
                math_span_count=sum(map(eq.math_count, kept)), equation_count=sum(map(eq.relation_count, kept)),
                derivation_count=count, derivation_sha256=passage_hash)
    if pin.get("doi"):
        spec["doi"] = pin["doi"]
    return data, spec


@contextmanager
def shard_file(info: dict, name: str, local: Path | None, stage: Path) -> Iterator[Path]:
    if local is not None:
        # The local pool also stores filtered shards. Verify every selected paper's
        # licence and text digest in extract(), independent of the enclosing file.
        yield local/name
        return
    revision = info["revision"]
    expected = info["shards"][name]
    if not re.fullmatch("[0-9a-f]{40}", revision) or not re.fullmatch("[0-9a-f]{64}", expected):
        raise ValueError("Invalid Common Pile snapshot pin")
    url = f"https://huggingface.co/datasets/common-pile/arxiv_papers/resolve/{revision}/{name}"
    with tempfile.TemporaryDirectory(dir=stage) as tmp:
        path = Path(tmp)/name
        digest = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=90) as response, path.open("xb") as dest:
            while block := response.read(1024*1024):
                digest.update(block)
                dest.write(block)
        if digest.hexdigest() != expected:
            raise ValueError("Upstream shard digest differs from the pinned revision")
        yield path


def replay(lock: Path, shards: Path | None, out: Path) -> None:
    info = json.loads(lock.read_bytes())
    pins = info["papers"]
    if (info["version"] != 1 or not pins or len({p["arxiv_id"] for p in pins}) != len(pins)
            or any(not SHARD.fullmatch(p["shard"]) for p in pins)):
        raise ValueError("Invalid preprint lock")
    if out.exists():
        raise ValueError("Choose a new output directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/"sources"
        stage.mkdir()
        results = []
        for name, group in groupby(sorted(pins, key=lambda p:p["shard"]), key=lambda p:p["shard"]):
            wanted = {p["arxiv_id"]:p for p in group}
            seen = set()
            with shard_file(info, name, shards, stage) as shard, gzip.open(shard) as f:
                for line in f:
                    row = json.loads(line)
                    key = row["id"]
                    if key not in wanted:
                        continue
                    pin = wanted[key]
                    data, spec = extract(row, pin)
                    if key in seen or any(pin[k] != spec[k] for k in
                                          ("sha256","math_span_count","equation_count","derivation_count","derivation_sha256")):
                        raise ValueError("Repeated source or changed equation inventory")
                    (stage/spec["path"]).write_bytes(data)
                    results.append(spec)
                    seen.add(key)
            if set(wanted) != seen:
                raise ValueError(f"Pinned article missing in {name}")
        (stage/"sources.json").write_text(json.dumps({"version":1, "sources":sorted(results,key=lambda r:r["id"])},
                                                    ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        stage.rename(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--lock", type=Path, default=Path(__file__).with_name("arxiv.lock.json"))
    cli.add_argument("--shards", type=Path, help="Local Medha or Common Pile shards. Omit to download the pinned upstream files one at a time.")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    replay(args.lock, args.shards, args.out)
