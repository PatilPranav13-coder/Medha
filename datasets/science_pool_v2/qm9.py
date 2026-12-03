"""Validate the original QM9 archive and export its characterized molecular properties."""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
import os
import re
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

from .collect import HERE, fetch

COLUMNS = ("A_GHz","B_GHz","C_GHz","dipole_D","polarizability_bohr3","HOMO_Eh","LUMO_Eh",
           "gap_Eh","r2_bohr2","ZPVE_Eh","U0_Eh","U298_Eh","H298_Eh","G298_Eh","Cv_cal_mol_K")


def finite(value: str) -> str:
    normalized = value.replace("*^","e")
    if not math.isfinite(float(normalized)):
        raise ValueError("Non-finite molecular property")
    return normalized


def properties(text: str, index: int) -> list:
    lines = text.splitlines()
    n = int(lines[0])
    fields = lines[1].split()
    if (not 1 <= n <= 29 or len(fields) != 17 or fields[0] != "gdb" or int(fields[1]) != index
            or len(lines) < n+5):
        raise ValueError(f"Invalid QM9 record {index}")
    elements: Counter[str] = Counter()
    for line in lines[2:n+2]:
        parts = line.split()
        if len(parts) != 5 or parts[0] not in {"H","C","N","O","F"}:
            raise ValueError(f"Unsupported atom row in {index}")
        for value in parts[1:]:
            finite(value)
        elements[parts[0]]+=1
    formula = "".join(e+(str(elements[e]) if elements[e]>1 else "") for e in ("C","H","F","N","O") if elements[e])
    return [index,formula,n,*map(finite,fields[2:])]


def export(root: Path, out: Path) -> dict:
    lock = json.loads((HERE/"qm9.lock.json").read_bytes())
    files = {Path(r["path"]).name:fetch(root,r) for r in lock}
    excluded = {int(line.split()[0]) for line in files["uncharacterized.txt"].read_text().splitlines()
                if line.split() and line.split()[0].isdigit()}
    if len(excluded) != 3054:
        raise ValueError("Unexpected QM9 geometry consistency list")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    seen = set()
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/"properties.gz"
        with stage.open("xb") as dest, gzip.GzipFile(filename="",mode="wb",fileobj=dest,mtime=0) as gz, \
                io.TextIOWrapper(gz,encoding="utf-8",newline="") as stream, \
                tarfile.open(files["dsgdb9nsd.xyz.tar.bz2"],"r|bz2") as archive:
            writer=csv.writer(stream,lineterminator="\n")
            writer.writerow(["qm9_id","formula","atom_count",*COLUMNS])
            for member in archive:
                match=re.fullmatch(r"dsgdb9nsd_([0-9]{6})\.xyz",member.name)
                if not match or not member.isfile() or not 1 <= member.size <= 32768:
                    raise ValueError("Unexpected item in QM9 archive")
                key=int(match[1])
                if key in seen or not 1<=key<=133885:
                    raise ValueError("Duplicate or invalid QM9 molecule ID")
                seen.add(key)
                with archive.extractfile(member) as src:
                    values=properties(src.read().decode("ascii"),key)
                if key not in excluded:
                    writer.writerow(values)
        if len(seen)!=133885 or not excluded.issubset(seen):
            raise ValueError("Incomplete QM9 archive")
        os.link(stage,out)
    return dict(checked=len(seen),excluded=len(excluded),exported=len(seen)-len(excluded))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    print(json.dumps(export(args.root,args.out)))
