"""Rebuild the local Nivaru tokenizer comparison corpus without downloading data.

Requires a local checkout including BASE and trusted GNU gettext catalogues
from Debian's Inkscape package (GNU GPL). Do not commit the extracted files.
"""
from __future__ import annotations

import argparse
import gettext
import hashlib
import json
import subprocess
import unicodedata
from collections import defaultdict
from pathlib import Path

BASE = "de1974657c3ecda3e31bc3a61fb2474cec6fe758"
LANGUAGES = ("en", "hi", "ta", "ml", "ar", "ru", "fr", "ja", "zh_CN", "de", "es", "mr", "gu", "ko")


def split(key: str) -> str:
    return "heldout" if int(hashlib.sha256(key.encode()).hexdigest(), 16) % 10 == 0 else "train"


def normalized(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join(text.split()))


def build(dest: Path, locales: Path) -> None:
    dest.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, dict[str, list[str]]] = {}
    seen: dict[str, str] = {}

    def save(language: str, groups: dict[str, list[str]]) -> None:
        manifest[language] = {}
        for side, rows in sorted(groups.items()):
            path = dest / f"{language}-{side}.txt"
            path.write_bytes(("\n".join(rows) + "\n").encode())
            manifest[language][side] = [path.name]

    for language in LANGUAGES:
        # English source strings come from the French message keys. Split by
        # source key for every translation. Never move a duplicate across splits.
        locale = "fr" if language == "en" else language
        with (locales / locale / "LC_MESSAGES/inkscape.mo").open("rb") as stream:
            entries = gettext.GNUTranslations(stream)._catalog
        groups: dict[str, list[str]] = defaultdict(list)
        for key in sorted(k for k in entries if isinstance(k, str) and k):
            source = key.split("\x04")[-1]
            text = source if language == "en" else entries[key]
            if not text.strip() or (language != "en" and text == source):
                continue
            side = split(normalized(source))
            if seen.setdefault(normalized(text), side) == side:
                groups[side].append(text)
        save(language, groups)

    # Keep entire Python modules together. Exclude test and training data files.
    def git(*args: str) -> str:
        return subprocess.check_output(["git", "--no-lazy-fetch", *args],
                                       cwd=Path(__file__).resolve().parents[1]).decode()

    names = git("ls-tree", "-r", "--name-only", BASE, "--", "backend/app", "medha_local_llm")
    groups = defaultdict(list)
    for name in names.splitlines():
        if name.endswith(".py") and "/tests/" not in name:
            data = git("show", f"{BASE}:{name}")
            side = split(name)
            if data.strip() and seen.setdefault(normalized(data), side) == side:
                groups[side].append(data)
    save("python", groups)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--locales", type=Path, default=Path("/usr/share/locale"))
    args = parser.parse_args()
    build(args.destination, args.locales)
