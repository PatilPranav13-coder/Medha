"""Rebuild a pinned collection of licensed Earth-science papers from publisher XML."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import time
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit


JOURNALS = {"hess", "os", "tc", "wes", "esurf", "amt", "gmd", "angeo", "ascmo"}
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
LINK = "{http://www.w3.org/1999/xlink}href"
LIMIT = 16 * 1024 * 1024
MODIFICATION = ("English author-written abstract and prose paragraphs extracted from publisher XML. "
                "Figures, tables, quotations, references, funding and contact details omitted.")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def urls(key: str) -> tuple[str, str]:
    match = re.fullmatch(r"([a-z]+)-([1-9][0-9]*)-([1-9][0-9]*)-(20[0-9]{2})", key)
    if not match or match[1] not in JOURNALS:
        raise ValueError("Unexpected publisher article identifier")
    journal, volume, page, year = match.groups()
    landing = f"https://{journal}.copernicus.org/articles/{volume}/{page}/{year}/"
    return landing, f"{landing}{key}.xml"


class PublisherRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old, new = urlsplit(req.full_url), urlsplit(newurl)
        if new.scheme != "https" or new.netloc != old.netloc:
            raise ValueError("Unexpected destination for a publisher redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(url: str) -> bytes:
    opener = urllib.request.build_opener(PublisherRedirect())
    request = urllib.request.Request(url, headers={"User-Agent": "MedhaResearchData/1.0 (+https://github.com/PatilPranav13-coder/Medha)"})
    for attempt in range(3):
        try:
            with opener.open(request, timeout=25) as page:
                data = page.read(LIMIT + 1)
            if len(data) > LIMIT:
                raise ValueError("Publisher response exceeds size limit")
            return data
        except (TimeoutError, OSError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("Unreachable retry state")


def words(element: ET.Element | None) -> str:
    return "" if element is None else " ".join("".join(element.itertext()).split())


def extract(key: str, raw: bytes) -> tuple[bytes, dict]:
    if len(raw) > LIMIT or b"<!ENTITY" in raw.upper():
        raise ValueError("Unexpected XML size or entity declaration")
    root = ET.fromstring(raw)
    if root.get("article-type") != "research-article" or root.get("{http://www.w3.org/XML/1998/namespace}lang") != "en":
        raise ValueError("Only English research articles enter this collection")
    meta = root.find("./front/article-meta")
    if meta is None or words(meta.find("article-id[@pub-id-type='doi']")).lower() != "10.5194/" + key:
        raise ValueError("DOI does not match the pinned article")
    licenses = meta.findall("permissions/license")
    links = {e.get(LINK, "").replace("http://", "https://") for item in licenses for e in item.iter("ext-link")}
    if len(licenses) != 1 or links != {LICENSE}:
        raise ValueError("Missing or ambiguous article-level CC BY 4.0 licence")
    authors = []
    for item in meta.findall("contrib-group/contrib[@contrib-type='author']"):
        name = " ".join(filter(None, (words(item.find("name/given-names")), words(item.find("name/surname")))))
        name = name or words(item.find("collab"))
        if not name:
            raise ValueError("Incomplete author attribution")
        authors.append(name)
    title = words(meta.find("title-group/article-title"))
    if not title or not authors:
        raise ValueError("Missing title or authors")

    excluded = {"fig", "table-wrap", "disp-quote", "boxed-text", "supplementary-material",
                "ref-list", "graphic", "disp-formula", "inline-formula", "fn", "media", "email"}

    def paragraphs(node: ET.Element):
        tag = node.tag.rsplit("}", 1)[-1]
        if tag in excluded:
            return
        if tag == "p":
            # Dropping a whole paragraph with an equation avoids changing its scientific meaning.
            if any(child.tag.rsplit("}", 1)[-1] in excluded for child in node.iter()):
                return
            text = words(node)
            if len(text) >= 80 and "@" not in text:
                yield text
            return
        for child in node:
            yield from paragraphs(child)

    sections = [node for path in ("./front/article-meta/abstract", "./body") if (node := root.find(path)) is not None]
    body = list(dict.fromkeys(p for node in sections for p in paragraphs(node)))
    if len(body) < 3:
        raise ValueError("Insufficient eligible author-written prose")
    landing, xml_url = urls(key)
    content = ("\n\n".join([title, *body]) + "\n").encode()
    credit = f"{', '.join(authors)}. {title}. {landing} CC BY 4.0 ({LICENSE}). {MODIFICATION}"
    return content, {"id": key, "title": title, "authors": authors, "source_url": landing,
                     "xml_url": xml_url, "doi": "10.5194/" + key, "license": "CC-BY-4.0",
                     "license_url": LICENSE, "attribution": credit, "approved_for_training": True,
                     "xml_sha256": sha(raw), "sha256": sha(content), "path": key + ".txt",
                     "family": key}


def replay(lock: Path, out: Path, cache: Path | None = None, offline: bool = False) -> None:
    snapshot = json.loads(lock.read_bytes())
    if snapshot.get("version") != 1 or not snapshot.get("papers"):
        raise ValueError("Expected a versioned, nonempty Medha source lock")
    if out.exists():
        raise ValueError("Choose a new output directory")
    if offline and cache is None:
        raise ValueError("Offline replay needs a local XML cache")
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "sources"
        stage.mkdir()

        def one(record: dict) -> dict:
            key = record["id"]
            _, url = urls(key)
            cached = cache / (key + ".xml") if cache is not None else None
            if cached is not None and cached.exists():
                if cached.stat().st_size > LIMIT:
                    raise ValueError(f"Oversized cache entry for {key}")
                raw = cached.read_bytes()
            elif offline:
                raise ValueError(f"Missing pinned XML in the offline cache for {key}")
            else:
                raw = download(url)
            if sha(raw) != record["xml_sha256"]:
                raise ValueError(f"Pinned XML changed for {key}; review before updating the lock")
            if cached is not None and not cached.exists():
                # Valid cache entries survive transient failures on later papers.
                with tempfile.TemporaryDirectory(dir=cache) as attempt:
                    pending = Path(attempt) / "verified.xml"
                    pending.write_bytes(raw)
                    try:
                        os.link(pending, cached)
                    except FileExistsError:
                        if sha(cached.read_bytes()) != record["xml_sha256"]:
                            raise ValueError(f"Conflicting cache entry for {key}")
            content, row = extract(key, raw)
            if row["sha256"] != record["sha256"] or record["split"] not in {"train", "validation"}:
                raise ValueError(f"Text digest or split mismatch for {key}")
            row["split"] = record["split"]
            row["family"] = record["family"]
            with (stage / row["path"]).open("xb") as stream:
                stream.write(content)
            return row

        with ThreadPoolExecutor(max_workers=3) as workers:
            rows = list(workers.map(one, snapshot["papers"]))
        (stage / "sources.json").write_bytes((json.dumps({"version": 1, "sources": rows},
                                                        ensure_ascii=False, indent=2) + "\n").encode())
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=Path(__file__).with_name("sources.lock.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="Reuse verified XML files across retries")
    parser.add_argument("--offline", action="store_true", help="Require every pinned XML file in the supplied cache")
    args = parser.parse_args()
    replay(args.lock, args.out, args.cache, args.offline)
