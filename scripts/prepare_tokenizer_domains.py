"""Build tokenizer comparisons from local inputs. No downloads or model training.

Run with python -m scripts.prepare_tokenizer_domains. Keep outputs private.
Requires the historical Inkscape/code inputs, GIMP translations, a Nivaru arXiv
JSONL shard with document licenses and OpenAssistant ready conversation trees.
"""
from __future__ import annotations

import argparse
import gettext
import gzip
import json
from copy import deepcopy
from pathlib import Path

from medha_local_llm.tokenizer_corpus import BALANCE_PRESETS
from scripts.prepare_tokenizer_benchmark import build, normalized, split

CC0 = "Creative Commons Zero - Public Domain - https://creativecommons.org/publicdomain/zero/1.0/"


def papers(path: Path) -> dict[str, list[str]]:
    """Take whole CC0 papers only. Keep versions of a paper on one side."""
    groups: dict[str, list[str]] = {"train": [], "heldout": []}
    seen: set[str] = set()
    with gzip.open(path, "rt", encoding="utf-8") as rows:
        for line in rows:
            paper = json.loads(line)
            if paper.get("metadata", {}).get("license") != CC0:
                continue
            key = paper["id"].split("v")[0]
            text = paper["text"]
            if key in seen or not 10_000 <= len(text) <= 100_000:
                continue
            seen.add(key)
            side = split(key)
            if len(groups[side]) < (24 if side == "train" else 8):
                groups[side].append(text)
            if len(groups["train"]) == 24 and len(groups["heldout"]) == 8:
                return groups
    raise ValueError("Insufficient eligible CC0 papers in this shard.")


def dialogue(message: dict, language: str, role: str = "prompter") -> list[str]:
    """Choose one reviewed, human-authored alternating path per tree."""
    if (message["lang"] != language or message["role"] != role or message.get("deleted")
            or message.get("synthetic") or message.get("review_result") is not True
            or not (message.get("text") or "").strip()):
        return []
    next_role = "assistant" if role == "prompter" else "prompter"
    branches = (dialogue(child, language, next_role) for child in message["replies"])
    return [message["text"], *max(branches, key=len, default=[])]


def conversations(path: Path) -> dict[str, dict[str, list[str]]]:
    groups: dict[str, dict[str, list[str]]] = {
        "chat_en": {"train": [], "heldout": []},
        "chat_ja": {"heldout": []},
        "chat_zh": {"heldout": []},
    }
    seen: set[str] = set()
    with gzip.open(path, "rt", encoding="utf-8") as rows:
        for line in rows:
            tree = json.loads(line)
            prompt = tree["prompt"]
            lang = prompt["lang"]
            if f"chat_{lang}" not in groups:
                continue
            turns = dialogue(prompt, lang)
            if len(turns) < 4:
                continue
            # Use a complete exchange, never alternate replies to the same
            # opening. Hold out *all* Japanese and Chinese conversations.
            key = normalized(turns[0])
            if key in seen:
                continue
            seen.add(key)
            side = split(key) if lang == "en" else "heldout"
            items = groups[f"chat_{lang}"][side]
            if len(items) < (400 if side == "train" else 100):
                items.append("\n".join(turns[:4]))
    if any(not rows for group in groups.values() for rows in group.values()):
        raise ValueError("Missing four-turn conversations for a required group.")
    return groups


def translations(locales: Path, lang: str) -> list[str]:
    """Exclude Inkscape holdout source keys and exact translation overlaps."""
    def catalogue(name: str) -> dict:
        with (locales / lang / "LC_MESSAGES" / (name + ".mo")).open("rb") as stream:
            return gettext.GNUTranslations(stream)._catalog

    seen = {normalized(text) for text in catalogue("inkscape").values()}
    records = catalogue("gimp30")
    texts = []
    for key in sorted(k for k in records if isinstance(k, str) and k):
        source = key.split("\x04")[-1]
        value = records[key]
        norm = normalized(value)
        if norm and norm not in seen and value != source and split(normalized(source)) == "train":
            texts.append(value)
            seen.add(norm)
    return texts


def add_transfer(dest: Path, locales: Path) -> None:
    """Extend only the evaluation split with unseen GTK and GLib translations."""
    manifest = json.loads((dest / "uniform.json").read_bytes())
    seen = set()
    for group in manifest.values():
        for filenames in group.values():
            for name in filenames:
                seen.update(normalized(line) for line in (dest / name).read_text(encoding="utf-8").splitlines())

    for lang in ("ml", "ta", "ar", "ja", "zh_CN"):
        selected = []
        for package in ("gtk30", "gtk30-properties", "glib20"):
            with (locales / lang / "LC_MESSAGES" / f"{package}.mo").open("rb") as stream:
                records = gettext.GNUTranslations(stream)._catalog
            for key in sorted(k for k in records if isinstance(k, str) and k):
                text = records[key]
                value = normalized(text)
                if not value or value in seen or value == normalized(key.split("\x04")[-1]):
                    continue
                seen.add(value)
                selected.append(text)
        if not selected:
            raise ValueError(f"No new translations for {lang}.")
        label = f"transfer_{lang}"
        path = dest / f"{label}.txt"
        path.write_bytes(("\n".join(selected) + "\n").encode())
        manifest[label] = {"heldout": [path.name]}
    (dest / "transfer.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def prepare(dest: Path, locales: Path, paper_path: Path, chat_path: Path) -> None:
    build(dest, locales)
    control = json.loads((dest / "manifest.json").read_bytes())
    uniform = deepcopy(control)

    def save(group: str, side: str, texts: list[str]) -> list[str]:
        paths = []
        for index, text in enumerate(texts):
            path = dest / f"{group}-{side}-{index:04d}.txt"
            path.write_bytes(text.encode("utf-8"))
            paths.append(path.name)
        return paths

    for lang in ("ja", "zh_CN"):
        lines = translations(locales, lang)
        uniform[lang]["train"].extend(save(lang, "gimp", ["\n".join(lines)]))
    groups = {"papers": papers(paper_path), **conversations(chat_path)}
    for name, group in groups.items():
        uniform[name] = {side: save(name, side, texts) for side, texts in group.items()}
        control[name] = {"heldout": uniform[name]["heldout"]}

    balanced = deepcopy(uniform)
    for lang in ("ja", "zh_CN", "python"):
        balanced[lang]["weight"] = BALANCE_PRESETS["ja-zh-code"][lang.split("_")[0]]
    for name, content in (("control", control), ("uniform", uniform), ("balanced", balanced)):
        (dest / f"{name}.json").write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--locales", type=Path, default=Path("/usr/share/locale"))
    parser.add_argument("--papers", required=True, type=Path)
    parser.add_argument("--chats", required=True, type=Path)
    parser.add_argument("--transfer", action="store_true",
                        help="Also prepare five evaluation-only groups from local GTK 3 and GLib catalogs.")
    args = parser.parse_args()
    prepare(args.destination, args.locales, args.papers, args.chats)
    if args.transfer:
        add_transfer(args.destination, args.locales)
