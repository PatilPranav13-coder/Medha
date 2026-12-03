"""Build and attach the reproducible chemistry, materials and simulation starter batch."""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
import zipfile
from pathlib import Path

from . import qm9
from .collect import HERE, digest, fetch, simulations
from .release import already_uploaded, attach, part_name, release_assets, upload


def build(root: Path, out: Path) -> list[dict]:
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    names={"readme.txt":"qm9-source-readme.txt","uncharacterized.txt":"qm9-geometry-exclusions.txt"}
    for collection in ("qm9","materials"):
        for pin in json.loads((HERE/(collection+".lock.json")).read_bytes()):
            src=fetch(root,pin)
            name=names.get(src.name,src.name)
            (out/name).symlink_to(src.resolve())
            row={"name":name,"bytes":pin["bytes"],"sha256":pin["sha256"],"role":"source",
                 "license":pin["license"],"authors":pin["authors"],"source":pin["source"],"doi":pin["doi"]}
            if src.name in names:
                row["role"]="source documentation"
            if collection=="materials":
                if src.suffix==".zip":
                    with zipfile.ZipFile(src) as archive:
                        if archive.testzip() is not None or len(archive.namelist())!=1:
                            raise ValueError("Invalid materials archive")
                        with archive.open(archive.namelist()[0]) as f:
                            row["records"]=len(json.load(f))
                else:
                    with src.open(encoding="utf-8", newline="") as f:
                        reader=csv.reader(f)
                        row["columns"]=len(next(reader))
                        row["records"]=sum(1 for _ in reader)
            rows.append(row)
    properties=out/"qm9-characterized.csv.gz"
    counts=qm9.export(root,properties)
    rows.append(dict(name=properties.name,role="derived",bytes=properties.stat().st_size,
                     sha256=digest(properties),license="CC0-1.0",parent="dsgdb9nsd.xyz.tar.bz2",**counts))
    sim=simulations()[0]
    path=fetch(root,sim)
    rows.append(dict(name=part_name(sim,0),role="source",bytes=path.stat().st_size,sha256=sim["sha256"],
                     license=sim["license"],source=sim["url"],upstream_split="train"))
    return rows


def publish_starter(root: Path) -> None:
    _,assets=release_assets()
    root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as directory:
        scratch=Path(directory)
        out=scratch/"assets"
        rows=build(root,out)
        sim=simulations()[0]
        for row in rows:
            if row["name"]!=part_name(sim,0):
                attach(out/row["name"],row["sha256"],row["bytes"],assets)
        if not already_uploaded(sim,assets):
            upload(sim,root/sim["path"],scratch,assets)
        for credit in (HERE/"SOURCE-CREDITS.md",HERE/"attribution/active_matter.md"):
            attach(credit,digest(credit),credit.stat().st_size,assets)
        manifest=out/"starter-inventory.json"
        manifest.write_text(json.dumps({"version":1,"assets":rows},indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
        attach(manifest,digest(manifest),manifest.stat().st_size,assets)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--publish",action="store_true",required=True)
    args=cli.parse_args()
    publish_starter(args.root)
