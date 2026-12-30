"""Reject checkpoint mismatches, lost exact answers and legacy score drops."""

import argparse
import json
from pathlib import Path

from scripts.audit_phase1 import compare


def retention_counts(rows: dict) -> dict:
    """Fail on individual losses even if other examples improved."""
    counts = dict.fromkeys(("before", "after", "total", "lost", "gained"), 0)
    if not rows:
        raise ValueError("Missing retention results.")
    for name, row in rows.items():
        if any(type(row[k]) is not int or row[k] < 0 for k in counts):
            raise ValueError(f"Invalid counts for {name}.")
        if (
            row["lost"]
            or row["before"] + row["gained"] != row["after"]
            or row["after"] > row["total"]
            or not row["total"]
        ):
            raise ValueError(f"Lost a previously correct answer or inconsistent counts in {name}.")
        for k in counts:
            counts[k] += row[k]
    return counts


def check(data: dict) -> dict:
    parent = data["training"]["training"]["parent_sha256"]
    candidate = data["training"]["sha256"]
    if parent == candidate or data["retention"]["sha256"] != [parent, candidate]:
        raise ValueError("Wrong checkpoint pair.")
    for expected, keys in (
        (parent, ("baseline", "prior_depth", "before_transfer")),
        (candidate, ("phase", "depth", "after_transfer")),
    ):
        if any(data[key]["sha256"] != expected for key in keys):
            raise ValueError("Mismatched evaluation checkpoint.")
    for part, score in (("regression", "exact"), ("generated", "all")):
        before, after = data["prior_depth"][part], data["depth"][part]
        if not before or before.keys() != after.keys():
            raise ValueError(f"Different {part} suites.")
        for suite, groups in before.items():
            if not groups or groups.keys() != after[suite].keys():
                raise ValueError(f"Different {suite} groups.")
            for label, row in groups.items():
                other = after[suite][label]
                if row["total"] != other["total"] or row["sha256"] != other["sha256"] or row[score] > other[score]:
                    raise ValueError(f"Changed inputs or lower score in {suite}/{label}.")
    prior = retention_counts(data["retention"]["groups"])
    if prior["total"] != 1050:
        raise ValueError("Incomplete 1,050-case retention suite.")
    changes = compare(data["baseline"]["generated"], data["phase"]["generated"])
    retention_counts(changes)
    for category in (("facts", "negated", "irrelevant"), ("multiply", "groups", "two_step", "division", "equations")):
        if not any(changes[k]["gained"] for k in category):
            raise ValueError("No evidence or arithmetic gain.")
    if data["after_transfer"]["controls"]["intercepted"]:
        raise ValueError("The specialist intercepted an unrelated control.")
    transfer = {}
    for label in ("multiplication", "division", "evidence", "outside_scope"):
        a, b = data["before_transfer"][label], data["after_transfer"][label]
        transfer[label] = compare({label: a}, {label: b})[label]
    return dict(prior=prior, changes=changes, transfer=retention_counts(transfer))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    print(json.dumps(check(json.loads(p.parse_args().scores.read_text())), indent=2))
