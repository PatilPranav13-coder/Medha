"""Check a paired multilingual comparison and emit the complete counts as CSV."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

from scripts.compare_tokenizer_v3 import PROFILES, SIZES
from scripts.prepare_tokenizer_v3 import LANGUAGES


def metrics(groups: dict) -> tuple[int, float]:
    """Pooled tokens across all files and equal-language mean tokens/1k chars."""
    languages = []
    for lang in LANGUAGES:
        pair = [groups[lang], groups["flores_" + lang]]
        languages.append(1000 * sum(r["tokens"] for r in pair) / sum(r["chars"] for r in pair))
    return sum(row["tokens"] for row in groups.values()), statistics.mean(languages)


def compare(reports: dict, sizes=SIZES, *, extra: dict | None = None) -> list[list]:
    """Fail closed on missing sizes, changed file sets or failed round trips."""
    if reports.keys() != PROFILES.keys():
        raise ValueError("Need exactly one report for each profile.")
    reference = reports["v1"]
    extra = extra or {}
    if extra.keys() & PROFILES.keys():
        raise ValueError("An alternative must not replace a primary profile.")
    rows = [["vocabulary", "group", "characters", *PROFILES, *extra]]
    for size in sizes:
        data = {}
        for profile, report in (reports | extra).items():
            if (report["heldout"] != reference["heldout"]
                    or (profile in extra and report["profile"] != "v3")
                    or (profile in reports and (report["profile"] != profile
                                                or report["training"] != reference["training"]))):
                raise ValueError("Tokenizer reports must use the same data and weights.")
            run = report["sizes"][str(size)]
            groups = run["groups"]
            expected = reference["sizes"][str(size)]["groups"]
            if (run["round_trips"] != len(groups) or groups.keys() != expected.keys()
                    or any(row["tokens"] < 1 or row["chars"] != expected[k]["chars"]
                           for k, row in groups.items())):
                raise ValueError("Mismatched groups or failed round trips.")
            data[profile] = groups
        scores = {key: metrics(groups) for key, groups in data.items()}
        for profile in PROFILES:
            if profile != "v3" and any(a >= b for a, b in zip(scores["v3"], scores[profile])):
                raise ValueError(f"v3 did not beat {profile} on both metrics at {size}.")
        for key, ref in expected.items():
            rows.append([size, key, ref["chars"], *(group[key]["tokens"] for group in data.values())])
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Parent directory containing each profile/report.json.")
    parser.add_argument("--han", action="store_true", help="Append 2x and 3x Japanese/Chinese weight experiments.")
    args = parser.parse_args()
    reports = {p: json.loads((args.root / p / "report.json").read_text(encoding="utf-8")) for p in PROFILES}
    extra = {}
    if args.han:
        for label in ("han", "han3"):
            name = "v3-han2" if label == "han" else "v3-han3"
            extra[name] = json.loads((args.root / label / "report.json").read_text(encoding="utf-8"))
    csv.writer(sys.stdout, lineterminator="\n").writerows(compare(reports, extra=extra))
