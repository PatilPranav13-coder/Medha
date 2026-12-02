"""Score blinded decisions and preserve all attempted cases in the coverage report."""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import NormalDist

from .protocol import CONTROL_DECISIONS, Row, digest, new_directory, rows, study, write_json
from .laws import agrees


_RESULT = re.compile(r"RESULT:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)\s+(.+)")
_CITATION = re.compile(r"\[([A-Za-z0-9_-]+)\]")
_CITATION_GROUP = re.compile(r"\[([^]\n]*\bE\d+\b[^]\n]*)\]")


def reported_decision(answer: str) -> str:
    lines = [line.strip() for line in answer.splitlines() if line.strip().startswith("DECISION:")]
    if not lines:
        return "MISSING"
    for choice in CONTROL_DECISIONS:
        if lines == ["DECISION: " + choice]:
            return choice
    return "INVALID"


def diagnostics(case: Row, submission: Row) -> dict[str, bool]:
    """Check explicit outputs. Human judges assess reasoning and evidential support."""
    answer = submission["answer"] or ""
    checks = case["checks"]
    result = {}
    if "law" in checks:
        result["predictive_law"] = agrees(answer,checks["law"])
    if "decision" in checks:
        result["model_discrimination"] = reported_decision(answer) == checks["decision"]
    if checks["numbers"]:
        text_lines = [line.strip() for line in answer.splitlines() if line.strip()]
        lines = [line for line in text_lines if line.startswith("RESULT:")]
        matches = [_RESULT.fullmatch(line) for line in lines]
        # Each RESULT refers to its corresponding requested quantity in prompt order.
        result["quantity_and_unit"] = (len(matches) == len(checks["numbers"]) and text_lines[-len(lines):] == lines) and all(
            m is not None and m[2].strip() == n["unit"]
            and math.isclose(float(m[1]), n["value"], rel_tol=0.0, abs_tol=n["atol"])
            for m, n in zip(matches, checks["numbers"])
        )
    if checks["citations"]:
        found = set(_CITATION.findall(answer))
        exhibit_ids = {e["id"] for e in case["evidence"]}
        result["exhibit_ids"] = (set(checks["citations"]) <= found <= exhibit_ids
                                 and all(group in exhibit_ids for group in _CITATION_GROUP.findall(answer)))
    return result


def _interval(wins: int, losses: int) -> list[float] | None:
    """Wilson interval for family win fraction conditional on a decisive family."""
    n = wins + losses
    if n == 0:
        return None
    z = NormalDist().inv_cdf(0.975)
    p, z2 = wins / n, z * z
    center = (p + z2 / (2 * n)) / (1 + z2 / n)
    radius = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return [max(0.0, center - radius), min(1.0, center + radius)]


def _wlt(counts: Counter) -> Row:
    return {k: counts[k] for k in ("left", "tie", "right")}


def score(run: Path, judgments: Path, out: Path | None = None) -> Row:
    identity, cases, _ = study(run)
    pairing = run / "pairing"
    coordinator = json.loads((pairing / "coordinator" / "pairing.json").read_text(encoding="utf-8"))
    review = rows(pairing / "reviewer" / "packets.jsonl")
    if coordinator["protocol"] != identity or coordinator["review_sha256"] != digest(review):
        raise ValueError("The blinded review packet or the prepared protocol changed.")
    votes, observed, unblinded = {}, set(), 0
    for v in rows(judgments):
        pair, winner = v.get("pair_id"), v.get("winner")
        if not isinstance(pair, str) or pair not in coordinator["keys"] or pair in observed:
            raise ValueError("A judgment ID is duplicated or belongs to a different study.")
        observed.add(pair)
        if winner is None:
            continue
        if winner not in ("A", "B", "tie", "unblinded") or not isinstance(v.get("reason"), str) or not v["reason"].strip():
            raise ValueError("Each judgment needs A, B, tie or unblinded and a written reason.")
        if winner == "unblinded":
            unblinded += 1
            continue
        key = coordinator["keys"][pair]
        votes[key["case_id"]] = "tie" if winner == "tie" else key[winner]

    submissions = coordinator["submissions"]
    totals = Counter(votes.values())
    by_family: dict[str, Counter] = defaultdict(Counter)
    by_category: dict[str, Counter] = defaultdict(Counter)
    machine: dict[str, dict[str, Row]] = {side: {} for side in submissions}
    decisions: dict[str, dict[str, Counter]] = {side: defaultdict(Counter) for side in submissions}
    for case in cases:
        key = case["id"]
        for group, name in ((by_family, case["family"]), (by_category, case["category"])):
            group[name]["attempted"] += 1
            if key in votes:
                group[name][votes[key]] += 1
        for side, responses in submissions.items():
            if "decision" in case["checks"]:
                expected = case["checks"]["decision"]
                decisions[side][expected][reported_decision(responses[key]["answer"] or "")] += 1
            for metric, passed in diagnostics(case, responses[key]).items():
                counter = machine[side].setdefault(metric, {"passed": 0, "attempted": 0})
                counter["attempted"] += 1
                counter["passed"] += int(passed)
    coverage = {s: dict(Counter(r["status"] for r in records.values())) for s, records in submissions.items()}
    complete = len(votes) == len(cases)
    family_summary = None
    if complete:
        families = Counter()
        for c in by_family.values():
            delta = c["left"] - c["right"]
            families["left" if delta > 0 else "right" if delta < 0 else "tie"] += 1
        family_summary = {
            **_wlt(families),
            "left_win_fraction_among_decisive_families_95pct_wilson": _interval(families["left"], families["right"]),
        }
    report = {"version": identity["version"], "requests_sha256": identity["requests_sha256"],
              "models": coordinator["models"], "attempted_cases": len(cases), "coverage": coverage,
              "provider_token_counts_supplied": {
                  s: sum(r["output_tokens"] is not None for r in records.values()) for s, records in submissions.items()},
              "reviewable_pairs": len(review), "judged_pairs": len(votes), "unblinded_pairs": unblinded,
              "status": "complete_on_this_bank" if complete else "incomplete",
              "case_preferences": _wlt(totals), "family_preferences": family_summary,
              "categories": {key: {"attempted": c["attempted"], **_wlt(c)} for key, c in by_category.items()},
              "machine_diagnostics": machine}
    if any(decisions.values()):
        report["control_decisions_expected_by_reported"] = decisions
    if out is not None:
        with new_directory(out) as directory:
            write_json(directory / "report.json", report)
            # Use fixed labels in Markdown; exact model identifiers live in JSON.
            text = ["# Scientific research comparison", "",
                    f"Study status: {report['status']}.", "",
                    f"Judged {len(votes)} of {len(cases)} attempted pairs. "
                    f"Left wins: {totals['left']}. Ties: {totals['tie']}. Right wins: {totals['right']}.", ""]
            if family_summary is not None:
                text.append(f"Family outcomes: {family_summary['left']} left wins, {family_summary['tie']} ties, "
                            f"{family_summary['right']} right wins.")
                interval = family_summary["left_win_fraction_among_decisive_families_95pct_wilson"]
                if interval:
                    text.append(f"Left win share among decisive families, 95% Wilson interval: "
                                f"{interval[0]:.1%} to {interval[1]:.1%}.")
            else:
                text.append("A complete pair of answers and a blind judgment for every case are needed "
                            "to calculate the family comparison.")
            text.append("Model identifiers, generation failures, coverage and automatic checks are in report.json.")
            (directory / "report.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    return report
