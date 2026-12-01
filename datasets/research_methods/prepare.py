"""Replay reviewed, licensed Carpentries prose ranges from pinned lesson revisions."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

LOCK = Path(__file__).with_name("lessons.lock.json")
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def source_bytes(path: Path, url: str, expected: str, download: bool) -> bytes:
    if path.is_file():
        raw = path.read_bytes()
    elif download:
        request = Request(url, headers={"User-Agent": "Medha-research-data/1.0"})
        with urlopen(request, timeout=30) as response:
            raw = response.read(2_000_001)
        if len(raw) > 2_000_000 or digest(raw) != expected:
            raise ValueError(f"Download length or digest mismatch for {path.name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(raw)
    else:
        raise FileNotFoundError(f"Missing pinned source {path}. Use --download to populate the cache.")
    if digest(raw) != expected:
        raise ValueError(f"Source digest mismatch for {path.name}")
    return raw


def prose(raw: bytes, ranges: list[list[int]]) -> bytes:
    lines = raw.decode("utf-8").splitlines()
    paragraphs = []
    previous = 0
    for start, end in ranges:
        if not previous < start <= end <= len(lines):
            raise ValueError("Reviewed ranges must be ordered and lie inside the pinned source.")
        previous = end
        paragraph = " ".join(line.strip() for line in lines[start - 1:end]).strip()
        # The lock selects authored instructional paragraphs. Refuse common markup
        # for code, embeds, quoted blocks and contact addresses if a range changes.
        if (not paragraph or re.search(r"[`@<>\[\]{}|]", paragraph)
                or any(line.lstrip().startswith((">", "!", ":::", "#", "~~~")) for line in lines[start-1:end])):
            raise ValueError("Reviewed selection contains non-prose markup or a contact address.")
        paragraphs.append(paragraph.replace("*", ""))
    if not paragraphs:
        raise ValueError("A lesson needs an explicitly reviewed prose range.")
    return ("\n\n".join(paragraphs) + "\n").encode("utf-8")


def prepare(cache: Path, out: Path, *, download: bool = False) -> dict:
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    configs = json.loads(LOCK.read_bytes())["curricula"]
    out.parent.mkdir(parents=True, exist_ok=True)
    sources = []
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "sources"
        stage.mkdir()
        for curriculum in configs:
            repo, revision = curriculum["repository"], curriculum["commit"]
            if not re.fullmatch(r"(swcarpentry|datacarpentry)/[A-Za-z0-9-]+", repo) or not re.fullmatch(r"[0-9a-f]{40}", revision):
                raise ValueError("A pinned Carpentries repository and full commit ID are required.")
            base = cache / repo.split("/")[1]
            raw_url = f"https://raw.githubusercontent.com/{repo}/{revision}"
            blob_url = f"https://github.com/{repo}/blob/{revision}"
            license_text = source_bytes(base / "LICENSE.md", raw_url + "/LICENSE.md",
                                        curriculum["license_sha256"], download).decode("utf-8")
            instructional = license_text.split("## Software", 1)[0]
            if ("## Instructional Material" not in instructional or "CC BY 4.0" not in instructional
                    or "Copyright (c) The Carpentries" not in instructional or LICENSE_URL not in license_text):
                raise ValueError(f"Instructional-material rights evidence missing for {repo}")
            for episode in curriculum["episodes"]:
                name = episode["file"]
                if not re.fullmatch(r"[a-z0-9-]+\.(Rmd|md)", name):
                    raise ValueError("Invalid episode name.")
                raw = source_bytes(base / "episodes" / name, f"{raw_url}/episodes/{name}", episode["sha256"], download)
                extracted = prose(raw, episode["ranges"])
                identifier = curriculum["family"] + "-" + name.split(".")[0]
                filename = identifier + ".txt"
                with (stage / filename).open("xb") as stream:
                    stream.write(extracted)
                url = f"{blob_url}/episodes/{name}"
                sources.append({
                    "approved_for_training": True,
                    "id": identifier, "path": filename, "sha256": digest(extracted), "split": "train",
                    "family": curriculum["family"], "title": episode["title"], "source_url": url,
                    "license": "CC-BY-4.0", "license_url": LICENSE_URL,
                    "attribution": f"{episode['title']}. Copyright (c) The Carpentries (https://carpentries.org/). "
                                   f"Source: {url}. License: {LICENSE_URL}. Adaptation: selected instructional "
                                   "paragraphs; joined line wraps and removed Markdown emphasis. "
                                   f"Rights notice: {blob_url}/LICENSE.md.",
                })
        manifest = {"version": 1, "sources": sources}
        (stage / "sources.json").write_bytes((json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode())
        stage.rename(out)
    return manifest


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--download", action="store_true", help="Fetch missing pinned files; default is offline")
    args = cli.parse_args()
    try:
        manifest = prepare(args.cache, args.out, download=args.download)
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
    print(f"Prepared {len(manifest['sources'])} reviewed teaching excerpts.")


if __name__ == "__main__":
    main()
