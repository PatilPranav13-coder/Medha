"""Replay the pinned four-field paper collection from NLM's public PMC Open Data archive."""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from datasets.scientific_papers.fetch import LICENSE, LIMIT, LINK, download, sha, words

FIELDS = {"physics", "chemistry", "materials", "engineering"}
BASE = "https://pmc-oa-opendata.s3.amazonaws.com"
ACCESSION = re.compile(r"PMC[1-9][0-9]*\.[1-9][0-9]*")
EXCLUDED = {"fig", "table-wrap", "table", "disp-quote", "boxed-text", "supplementary-material",
            "graphic", "inline-graphic", "disp-formula", "inline-formula", "math", "tex-math", "fn",
            "media", "email", "ref-list", "ext-link", "permissions", "attrib", "license", "statement",
            "preformat", "code", "sub", "sup"}
MODIFICATION = ("Selected English prose from the abstract and body. Paragraphs with equations, subscripts, "
                "superscripts, third-party figures, links or quotations were omitted. "
                "Source: U.S. National Library of Medicine, PMC Open Data, frozen article version; "
                "later revisions may exist.")


def prefix(accession: str) -> str:
    if not ACCESSION.fullmatch(accession):
        raise ValueError("Invalid versioned PMC accession")
    return f"{BASE}/{accession}/{accession}"


def paragraphs(node: ET.Element) -> Iterator[str]:
    tag = node.tag.split("}")[-1]
    if tag in EXCLUDED:
        return
    if tag == "p":
        # Preserve whole paragraphs. Dropping only an exponent or an equation can invert a claim.
        if all(child.tag.split("}")[-1] not in EXCLUDED for child in node.iter()):
            text = words(node)
            if len(text) >= 100 and "@" not in text:
                yield text
        return
    for child in node:
        yield from paragraphs(child)


def extract(accession: str, doi: str, field: str, split: str, metadata: bytes, raw: bytes, *,
            equations: bool = False, derivations: bool = False) -> tuple[bytes, dict]:
    url = prefix(accession)
    if field not in FIELDS or split not in {"train", "validation"}:
        raise ValueError("Unknown discipline or split")
    pmc, version = accession.split(".")
    meta = json.loads(metadata)
    if (meta.get("pmcid") != pmc or meta.get("version") != int(version) or meta.get("doi", "").casefold() != doi
            or not re.fullmatch(r"10\.\d{4,9}/[^\s]+", doi) or meta.get("is_pmc_openaccess") is not True
            or meta.get("is_retracted") is not False or meta.get("is_manuscript") is not False
            or meta.get("license_code") != "CC BY"):
        raise ValueError("Ineligible article, revision, licence or retraction status")
    if len(raw) > LIMIT or b"<!ENTITY" in raw.upper():
        raise ValueError("Oversized XML or entity declaration")
    article = ET.fromstring(raw)
    if (article.tag != "article" or article.get("article-type") != "research-article"
            or article.get("{http://www.w3.org/XML/1998/namespace}lang", "").casefold() != "en"):
        raise ValueError("Expected an English original research article")
    front = article.find("front/article-meta")
    if (front is None or words(front.find("article-id[@pub-id-type='pmcid-ver']")) != accession
            or words(front.find("article-id[@pub-id-type='doi']")).casefold() != doi):
        raise ValueError("XML article identity differs from metadata")
    licenses = front.findall("permissions/license")
    links = set()
    for license_node in licenses:
        for child in license_node.iter():
            values = [child.get(LINK, "")]
            if child.tag.split("}")[-1] == "license_ref":
                values.append(words(child))
            for value in values:
                if value and (child is license_node or child.tag.split("}")[-1] == "license_ref"
                              or "creativecommons.org/" in value):
                    links.add(value.replace("http://", "https://").rstrip("/") + "/")
    if len(licenses) != 1 or links != {LICENSE}:
        raise ValueError("Missing or conflicting article-level CC BY 4.0 permission")
    title = words(front.find("title-group/article-title"))
    authors = []
    for contrib in front.findall("contrib-group/contrib[@contrib-type='author']"):
        name = " ".join(filter(None, (words(contrib.find("name/given-names")), words(contrib.find("name/surname")))))
        name = name or words(contrib.find("collab"))
        if not name:
            raise ValueError("Incomplete author name")
        authors.append(name)
    if not title or not authors:
        raise ValueError("Missing title or authors")
    sections = [node for path in ("front/article-meta/abstract", "body") if (node := article.find(path)) is not None]
    equation_info = {}
    modification = MODIFICATION
    extract_blocks = paragraphs
    equations = equations or derivations
    if equations:
        from datasets.multidisciplinary_papers.equations import CLOSE, NOTE, OPEN, blocks, math_count, relation_count
        if any(OPEN in value or CLOSE in value for value in article.itertext()):
            raise ValueError("Source contains a reserved equation delimiter")
        modification, extract_blocks = NOTE, blocks
    if derivations:
        from datasets.multidisciplinary_papers import derivations as derivation_text
        if any(derivation_text.OPEN in value or derivation_text.CLOSE in value for value in article.itertext()):
            raise ValueError("Source contains a reserved derivation delimiter")
        modification, extract_blocks = derivation_text.NOTE, derivation_text.blocks
    body = list(dict.fromkeys(p for section in sections for p in extract_blocks(section)))
    if equations:
        count = sum(map(relation_count, body))
        if not count:
            raise ValueError("Paper needs a supported quantitative equation")
        equation_info = {"equation_count": count, "math_span_count": sum(map(math_count, body))}
    if derivations:
        count, fingerprint = derivation_text.inventory(body)
        if not count:
            raise ValueError("Paper needs an intact mathematical transition in author prose")
        equation_info.update(derivation_count=count, derivation_sha256=fingerprint)
    if len(body) < 3 or sum(map(len, body)) < 1800:
        raise ValueError("Insufficient eligible prose")
    data = ("\n\n".join([title, *body]) + "\n").encode()
    source_id = accession.lower().replace(".", "-v")
    credit = f"{', '.join(authors)}. {title}. https://doi.org/{doi}. CC BY 4.0 ({LICENSE}). {modification}"
    return data, {"id": source_id, "path": source_id + ".txt", "doi": doi, "title": title, "authors": authors,
                  "family": pmc.lower(), "discipline": field, "split": split, "sha256": sha(data),
                  "source_url": f"https://pmc.ncbi.nlm.nih.gov/articles/{pmc}/", "xml_url": url + ".xml",
                  "xml_sha256": sha(raw), "license": "CC-BY-4.0", "license_url": LICENSE,
                  "attribution": credit, "approved_for_training": True, **equation_info}


def cached(path: Path, url: str, expected: str, offline: bool) -> bytes:
    if path.is_file():
        if path.stat().st_size > LIMIT:
            raise ValueError("Oversized cached source")
        value = path.read_bytes()
    elif offline:
        raise ValueError("Missing source in offline cache")
    else:
        value = download(url)
    if sha(value) != expected:
        raise ValueError(f"Changed source at {url}; review the new revision before updating the lock")
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
            pending = Path(scratch) / "verified"
            pending.write_bytes(value)
            try:
                os.link(pending, path)
            except FileExistsError:
                if sha(path.read_bytes()) != expected:
                    raise ValueError("Conflicting cache entry")
    return value


def replay(lock: Path, cache: Path, out: Path, offline: bool) -> None:
    frozen = json.loads(lock.read_bytes())
    rows = frozen["papers"]
    if (frozen["version"] not in {1, 2, 3} or not rows or len({r["doi"] for r in rows}) != len(rows)
            or len({r["accession"].split(".")[0] for r in rows}) != len(rows)):
        raise ValueError("Expected distinct papers and DOIs")
    if out.exists():
        raise ValueError("Choose a new output directory")
    cache.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "sources"
        stage.mkdir()

        def one(row: dict) -> dict:
            accession = row["accession"]
            url = prefix(accession)
            meta, raw = [cached(cache / (accession + ext), url + ext, row[key], offline)
                         for ext, key in ((".json", "metadata_sha256"), (".xml", "xml_sha256"))]
            equations = frozen["version"] >= 2
            derivations = frozen["version"] == 3
            data, source = extract(accession, row["doi"], row["discipline"], row["split"], meta, raw,
                                   equations=equations, derivations=derivations)
            if "title" in row and row["title"] != source["title"]:
                raise ValueError(f"Changed article title for {accession}")
            if derivations and (type(row.get("derivation_count")) is not int
                                or row["derivation_count"] != source["derivation_count"]
                                or row.get("derivation_sha256") != source["derivation_sha256"]):
                raise ValueError(f"Changed derivation inventory for {accession}")
            if equations and (type(row.get("equation_count")) is not int or row["equation_count"] != source["equation_count"]):
                raise ValueError(f"Changed equation count for {accession}")
            if equations and (type(row.get("math_span_count")) is not int or row["math_span_count"] != source["math_span_count"]):
                raise ValueError(f"Changed math span count for {accession}")
            if sha(data) != row["sha256"]:
                raise ValueError(f"Changed extracted text for {accession}")
            (stage / source["path"]).write_bytes(data)
            return source

        with ThreadPoolExecutor(max_workers=3) as pool:
            sources = list(pool.map(one, rows))
        (stage / "sources.json").write_bytes((json.dumps({"version": 1, "sources": sources},
                                                       ensure_ascii=False, indent=2) + "\n").encode())
        stage.rename(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--lock", type=Path, default=Path(__file__).with_name("sources.lock.json"))
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    replay(args.lock, args.cache, args.out, args.offline)
