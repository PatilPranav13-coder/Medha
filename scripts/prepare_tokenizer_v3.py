"""Build a balanced tokenizer corpus from local files. No fetches or model training."""
from __future__ import annotations

import argparse
import gettext
import json
import subprocess
import tarfile
from pathlib import Path

from scripts.prepare_tokenizer_benchmark import normalized, split
from scripts.prepare_tokenizer_domains import conversations, papers

SOURCE = "b35a75a7e18796c41303c2e5ed2ac41447bb6380"
LANGUAGES = {
    "en": "eng", "hi": "hin", "mr": "mar", "bn": "ben", "ta": "tam", "ml": "mal",
    "gu": "guj", "te": "tel", "ar": "ara", "ja": "jpn", "zh_CN": "zho_simpl", "ko": "kor",
    "ru": "rus", "de": "deu", "es": "spa", "fr": "fra",
}
CATALOGS = ("inkscape", "gimp30", "gimp30-std-plug-ins", "gtk30", "gtk30-properties", "glib20")
TARGET = 1_000_000


def prose(archive: Path) -> dict[str, str]:
    """Read the aligned FLORES devtest set only. Never extract archive paths."""
    result = {}
    with tarfile.open(archive, "r:gz") as bundle:
        for language, code in LANGUAGES.items():
            member = bundle.getmember(f"flores101_dataset/devtest/{code}.devtest")
            if not member.isfile() or member.size > 4_000_000:
                raise ValueError("Invalid FLORES devtest member.")
            with bundle.extractfile(member) as stream:
                result[language] = stream.read().decode("utf-8")
            if len(result[language].splitlines()) != 1012:
                raise ValueError("Expected all 1,012 FLORES-101 devtest sentences.")
    return result


def translations(locales: Path, language: str, reserved: set[str]) -> dict[str, list[str]]:
    """Group translations of the same prompt by normalized source across packages."""
    groups: dict[str, list[str]] = {"train": [], "heldout": []}
    locale = "fr" if language == "en" else language
    seen = set()
    for package in CATALOGS:
        path = locales / locale / "LC_MESSAGES" / (package + ".mo")
        if not path.exists():
            continue
        with path.open("rb") as stream:
            entries = gettext.GNUTranslations(stream)._catalog
        for key in sorted(k for k in entries if isinstance(k, str) and k):
            source = key.split("\x04")[-1]
            value = source if language == "en" else entries[key]
            text = normalized(value)
            if not text or text in seen or text in reserved:
                continue
            if language != "en" and text == normalized(source):
                continue
            groups[split(normalized(source))].append(value)
            seen.add(text)
    if not all(groups.values()):
        raise ValueError(f"Missing local translations for {language}.")
    return groups


def code(group: str) -> dict[str, list[str]]:
    """Pin the code snapshot and split whole modules before tokenization."""
    def git(*args: str) -> str:
        return subprocess.check_output(["git", "--no-lazy-fetch", *args],
                                       cwd=Path(__file__).resolve().parents[1]).decode()

    roots = ("backend/app", "medha_local_llm") if group == "python" else ("frontend/src", "frontend/script.js")
    names = git("ls-tree", "-r", "--name-only", SOURCE, "--", *roots).splitlines()
    groups: dict[str, list[str]] = {"train": [], "heldout": []}
    seen = set()
    for name in names:
        if "/tests/" in name or not name.endswith((".py", ".ts", ".tsx", ".js")):
            continue
        text = git("show", f"{SOURCE}:{name}")
        key = normalized(text)
        if key and key not in seen:
            groups[split(name)].append(text)
            seen.add(key)
    return groups


def prepare(dest: Path, locales: Path, archive: Path, shard: Path, chats: Path) -> None:
    dest.mkdir(parents=True, exist_ok=False)
    evaluation = prose(archive)
    reserved = {normalized(line) for text in evaluation.values() for line in text.splitlines()}
    groups = {lang: translations(locales, lang, reserved) for lang in LANGUAGES}
    groups.update({name: code(name) for name in ("python", "web")})
    groups.update({"papers": papers(shard), **conversations(chats)})
    # Remove whole-entry collisions across labels, giving held-out text priority.
    for group in groups.values():
        reserved.update(normalized(text) for text in group["heldout"])
    manifest = {}
    for label, parts in groups.items():
        entry = {}
        for side, rows in parts.items():
            if side == "train":
                rows = [row for row in rows if normalized(row) not in reserved]
            data = "\n".join(rows) + "\n"
            if not data.strip():
                raise ValueError(f"Empty {label} {side} split.")
            filename = f"{label}-{side}.txt"
            (dest / filename).write_bytes(data.encode())
            entry[side] = [filename]
            if side == "train":
                entry["weight"] = max(1, round(TARGET / len(data)))
        manifest[label] = entry
    for lang, text in evaluation.items():
        filename = f"flores-{lang}.txt"
        (dest / filename).write_bytes(text.encode())
        manifest["flores_" + lang] = {"heldout": [filename]}
    write_manifests(dest, manifest)


def write_manifests(dest: Path, manifest: dict) -> None:
    """A separate sensitivity run for the two large Han character inventories."""
    for filename, multiplier in (("manifest.json", 1), ("han.json", 2), ("han3.json", 3)):
        data = dict(manifest)
        for lang in ("ja", "zh_CN"):
            data[lang] = dict(manifest[lang], weight=multiplier * manifest[lang]["weight"])
        (dest / filename).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--locales", type=Path, default=Path("/usr/share/locale"))
    for name in ("flores", "papers", "chats"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.destination, args.locales, args.flores, args.papers, args.chats)
