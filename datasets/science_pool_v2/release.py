"""Publish verified simulation files to a GitHub draft release from a transfer machine."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from .collect import CHUNK, HERE, digest, fetch, select, simulations

REPO = "PatilPranav13-coder/Medha"
TAG = "medha-science-pool-1tb"
PART_BYTES = 1_900_000_000


def gh(*args: str) -> bytes:
    return subprocess.check_output(["gh", *args])


def release_assets() -> tuple[int,dict]:
    api = f"repos/{REPO}/releases"
    # A draft tag may have no Git ref. gh release view resolves it for authenticated collaborators.
    url = json.loads(gh("release","view",TAG,"-R",REPO,"--json","apiUrl,isDraft,tagName"))
    if not url["isDraft"] or url["tagName"] != TAG:
        raise ValueError("Expected the designated Medha draft release")
    release = int(url["apiUrl"].split("/")[-1])
    pages = gh("api","--paginate",f"{api}/{release}/assets?per_page=100","--jq",".[] | @json")
    assets = [json.loads(line) for line in pages.splitlines()]
    return release,{a["name"]:a for a in assets}


def part_name(row: dict, i: int) -> str:
    base = row["dataset"]+"--"+row["file"]
    count = math.ceil(row["bytes"]/PART_BYTES)
    return base if count == 1 else f"{base}.part-{i+1:03d}-of-{count:03d}"


def matches(asset: dict, sha: str, size: int) -> bool:
    return asset.get("state")=="uploaded" and asset.get("size")==size and asset.get("digest")=="sha256:"+sha


def complete(row: dict, receipt: dict, assets: dict) -> bool:
    parts = receipt.get("parts")
    if (receipt.get("source_sha256")!=row["sha256"] or receipt.get("source_bytes")!=row["bytes"]
            or not isinstance(parts,list) or len(parts)!=math.ceil(row["bytes"]/PART_BYTES)):
        return False
    for i,part in enumerate(parts):
        name=part_name(row,i)
        size=min(PART_BYTES,row["bytes"]-i*PART_BYTES)
        if (not isinstance(part,dict) or part.get("name")!=name or part.get("bytes")!=size
                or not isinstance(part.get("sha256"),str) or not re.fullmatch("[a-f0-9]{64}",part["sha256"])
                or not matches(assets.get(name,{}),part["sha256"],size)):
            return False
    return len(parts)>1 or parts[0]["sha256"]==row["sha256"]


def attach(path: Path, sha: str, size: int, assets: dict) -> None:
    existing=assets.get(path.name)
    if existing is None:
        # A competing transfer may finish this upload first. Accept only byte-identical assets.
        attempt=subprocess.run(["gh","release","upload",TAG,str(path),"-R",REPO],check=False)
        _,updated=release_assets()
        assets.update(updated)
        existing=assets.get(path.name,{})
        if not matches(existing,sha,size):
            raise RuntimeError(f"Unverified GitHub upload for {path.name} (exit {attempt.returncode})")
    if not matches(existing,sha,size):
        raise ValueError(f"Conflicting release asset {path.name}")


def upload(row: dict, local: Path, scratch: Path, assets: dict) -> None:
    # Verify the source again by hashing exactly the parts whose digests are uploaded.
    inventory=[]
    source_hash=hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=scratch) as directory, local.open("rb") as src:
        tmp=Path(directory)
        for i in range(math.ceil(row["bytes"]/PART_BYTES)):
            part=tmp/part_name(row,i)
            remaining=min(PART_BYTES,row["bytes"]-i*PART_BYTES)
            sha=hashlib.sha256()
            with part.open("xb") as dest:
                while remaining:
                    block=src.read(min(CHUNK,remaining))
                    if not block:
                        raise ValueError("Truncated simulation file")
                    remaining-=len(block)
                    source_hash.update(block)
                    sha.update(block)
                    dest.write(block)
            size=part.stat().st_size
            attach(part,sha.hexdigest(),size,assets)
            inventory.append(dict(name=part.name,bytes=size,sha256=sha.hexdigest()))
            part.unlink()
        if src.read(1) or source_hash.hexdigest()!=row["sha256"]:
            raise ValueError("Source changed during publication")
        receipt=dict(source_sha256=row["sha256"],source_bytes=row["bytes"],path=row["path"],parts=inventory)
        manifest=tmp/("source-"+row["sha256"]+".json")
        manifest.write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n",encoding="utf-8")
        attach(manifest,digest(manifest),manifest.stat().st_size,assets)
        if not complete(row,receipt,assets):
            raise ValueError("Incomplete source after upload")


def already_uploaded(row: dict, assets: dict) -> bool:
    manifest=assets.get("source-"+row["sha256"]+".json")
    if manifest is None:
        return False
    raw=gh("api","-H","Accept: application/octet-stream",f"repos/{REPO}/releases/assets/{manifest['id']}")
    if not matches(manifest,hashlib.sha256(raw).hexdigest(),len(raw)) or not complete(row,json.loads(raw),assets):
        raise ValueError("Release receipt or component data failed verification")
    return True


def publish(rows: list[dict], scratch: Path) -> int:
    scratch.mkdir(parents=True,exist_ok=True)
    _,assets=release_assets()
    verified=0
    for row in rows:
        if not already_uploaded(row,assets):
            if shutil.disk_usage(scratch).free < row["bytes"]+min(PART_BYTES,row["bytes"])+32*1024**2:
                raise OSError(f"Scratch space too small to verify and publish {row['path']}")
            with tempfile.TemporaryDirectory(dir=scratch) as work:
                root=Path(work)
                local=fetch(root,row)
                upload(row,local,root,assets)
        verified+=row["bytes"]
        print(f"Confirmed {verified:,} source bytes in the draft release",flush=True)
    return verified


def progress() -> dict:
    _, assets = release_assets()
    rows = simulations()
    completed = [r for r in rows if already_uploaded(r, assets)]
    source_bytes = sum(r["bytes"] for r in completed)
    other = 0
    for filename in ("qm9.lock.json", "materials.lock.json"):
        for row in json.loads((HERE/filename).read_bytes()):
            name = Path(row["path"]).name
            name = {"readme.txt":"qm9-source-readme.txt","uncharacterized.txt":"qm9-geometry-exclusions.txt"}.get(name,name)
            if matches(assets.get(name,{}), row["sha256"], row["bytes"]):
                other += row["bytes"]
    verified = source_bytes + other
    return {"completed_simulation_files":len(completed), "uploaded_simulation_bytes":source_bytes,
            "uploaded_chemistry_materials_and_support_bytes":other, "verified_source_bytes_on_github":verified,
            "remaining_to_one_decimal_TB_on_github":max(10**12-verified,0)}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scratch",type=Path)
    qty=cli.add_mutually_exclusive_group(required=True)
    qty.add_argument("--all",action="store_true")
    qty.add_argument("--files",type=int)
    qty.add_argument("--status",action="store_true")
    opts=cli.parse_args()
    if opts.status:
        print(json.dumps(progress(),indent=2))
    else:
        if opts.scratch is None:
            cli.error("--scratch is required for upload")
        publish(select(simulations(),opts.files,None),opts.scratch)
