"""Download the pinned scientific payloads into an existing or new local pool."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
CHUNK = 4 * 1024 * 1024
HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def simulations() -> list[dict]:
    lock = json.loads((HERE/"simulations.lock.json").read_bytes())
    sets = {s["dataset"]:s for s in lock["datasets"]}
    files = []
    seen = set()
    for entry in lock["files"]:
        dataset, name = entry["dataset"], entry["file"]
        src = sets[dataset]
        revision = src["revision"]
        if (not re.fullmatch(r"[a-zA-Z0-9_]+", dataset) or not re.fullmatch(r"[a-zA-Z0-9_.-]+\.hdf5", name)
                or src["repository"] != "polymathic-ai/"+dataset or src["license"] != "CC-BY-4.0"
                or not re.fullmatch("[0-9a-f]{40}",revision) or not re.fullmatch("[0-9a-f]{64}",entry["sha256"])
                or entry["sha256"] in seen or type(entry["bytes"]) is not int or entry["bytes"] <= 0):
            raise ValueError("Invalid or duplicate simulation pin")
        seen.add(entry["sha256"])
        files.append(dict(entry,path=f"simulations/{dataset}/train/{name}",
                          url=f"https://huggingface.co/datasets/{src['repository']}/resolve/{revision}/data/train/{quote(name)}",
                          license=src["license"],revision=revision,split="train"))
    if sum(r["bytes"] for r in files) != lock["source_bytes"] or lock["source_bytes"] < lock["target_bytes"]:
        raise ValueError("Source inventory totals do not match the target")
    return files


def fetch(root: Path, row: dict) -> Path:
    base = root.resolve()
    dest = (base/row["path"]).resolve()
    if not dest.is_relative_to(base):
        raise ValueError("Data path outside the pool")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if dest.stat().st_size != row["bytes"] or digest(dest) != row["sha256"]:
            raise ValueError(f"Existing file differs from source pin: {row['path']}")
        return dest
    if shutil.disk_usage(dest.parent).free < row["bytes"] + 32*1024**2:
        raise OSError(f"Insufficient free space for {row['path']} ({row['bytes']} bytes)")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        part = Path(tmp)/"payload"
        sha = hashlib.sha256()
        size = 0
        request = urllib.request.Request(row["url"],headers={"User-Agent":"MedhaScientificPool/2"})
        with urllib.request.urlopen(request,timeout=150) as response, part.open("xb") as stream:
            while block := response.read(CHUNK):
                if size == 0 and dest.suffix == ".hdf5" and not block.startswith(HDF5_MAGIC):
                    raise ValueError("Expected HDF5 scientific data")
                size += len(block)
                if size > row["bytes"]:
                    raise ValueError("Source exceeds pinned file size")
                stream.write(block)
                sha.update(block)
        if size != row["bytes"] or sha.hexdigest() != row["sha256"]:
            raise ValueError(f"Source failed the size or SHA-256 check: {row['path']}")
        try:
            os.link(part, dest)
        except FileExistsError:
            if digest(dest) != row["sha256"]:
                raise ValueError("Concurrent download produced different bytes")
    return dest


def select(rows: list[dict], wanted: int | None, budget: int | None) -> list[dict]:
    if wanted is not None and wanted <= 0 or budget is not None and budget <= 0:
        raise ValueError("Specify a positive source count or byte budget")
    picked = []
    total = 0
    for row in rows:
        if wanted is not None and len(picked) == wanted:
            break
        if budget is not None and total+row["bytes"] > budget:
            continue
        picked.append(row)
        total += row["bytes"]
    return picked


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    limit=cli.add_mutually_exclusive_group(required=True)
    limit.add_argument("--files",type=int)
    limit.add_argument("--all",action="store_true")
    limit.add_argument("--max-bytes",type=int)
    opts=cli.parse_args()
    selected=select(simulations(),opts.files,opts.max_bytes)
    total=0
    for row in selected:
        fetch(opts.root,row)
        total+=row["bytes"]
        print(f"Verified {row['path']} ({total:,} cumulative selected bytes)",flush=True)
