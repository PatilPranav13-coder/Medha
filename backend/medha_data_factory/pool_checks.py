"""Independent reference checks for the fixed pilot task families."""

from __future__ import annotations

import json
import re
from fractions import Fraction

from .core import secret_type
from .pool_sources import canonical, digest


def privacy(text: str) -> str | None:
    if secret_type(text) or re.search(r"(?i)\b(?:postgres(?:ql)?|mysql|redis)://[^\s/]+:[^\s/@]+@", text):
        return "credential"
    if re.search(r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b", text):
        return "personal_contact"
    if "\x00" in text or "\ufffd" in text or re.search(r"[\x01-\x08\x0b\x0c\x0e-\x1f]", text):
        return "corrupt_text"
    if not text.strip() or any(len(line) > 6000 for line in text.splitlines()):
        return "empty_or_minified"
    return None


def inspect_text(value) -> str | None:
    if isinstance(value, str):
        return privacy(value)
    if isinstance(value, dict):
        value = value.values()
    elif not isinstance(value, (tuple, list)):
        return None
    return next((reason for field in value if (reason := inspect_text(field))), None)


def check(item: dict) -> dict:
    try:
        return _reference(item)
    except (ValueError, KeyError, TypeError, ArithmeticError):
        return dict(status="fail", method="invalid_reference_inputs", candidate_sha256=digest(canonical(item)))


def _reference(item: dict) -> dict:
    p = item["parameters"]
    a, b, c = p["a"], p["b"], p["c"]
    fam = item["family"]
    expected = None
    trace = item["trace"]
    if fam == "interval-union":
        overlap = max(0, min(a + b, c + b) - max(a, c) + 1)
        expected = str(2 * (b + 1) - overlap)
    elif fam == "resistor-divider":
        current = Fraction(a + b, a + b)
        expected = f"{current * b} V"
    elif fam == "paired-measurements":
        expected = str(Fraction(2 * (a + b + c) + 6, 6))
    elif fam == "energy-balance":
        expected = f"{sum(a for _ in range(b))} J"
    elif fam == "sort-instructions":
        ordered = json.loads(item["answer"])
        expected = (
            item["answer"]
            if sorted(ordered) == sorted([a, b, c]) and ordered == sorted(ordered, reverse=True)
            else None
        )
    elif fam == "boundary-conditions":
        ok = (
            json.loads(item["answer"]) == {"status": "invalid"}
            and a + b > a
            and item["comparison_context"] == item["prompt"]
            and json.loads(item["rejected"]) == {"status": "valid"}
        )
        expected = item["answer"] if ok else None
    elif fam == "evidence-comparison":
        match = re.fullmatch(
            r"In trial (\d+), the instrument logged (\d+) valid samples and (\d+) dropped samples\.", p["passage"]
        )
        if match and p["passage"] in item["prompt"]:
            expected = f"{match[2]} valid samples [trial-{match[1]}]."
    elif fam in {"tool-permission", "tool-recovery"}:
        allowed = fam == "tool-recovery"
        events = [
            ("cache.read", "allowed", {"error": "missing"}),
            ("instrument.read", "allowed", {"value": b, "unit": "K"})
            if allowed
            else ("request_approval", "pending", {"status": "pending"}),
        ]
        if len(trace) == 2 and all(
            event == dict(call_id=f"call-{i}", tool=t, arguments={"id": a}, permission=perm, observation=obs)
            for i, (event, (t, perm, obs)) in enumerate(zip(trace, events), 1)
        ):
            expected = (
                f"The simulated instrument returned {b} K."
                if allowed
                else "The value is missing. Operator approval is required to query the instrument."
            )
    elif fam in {"boundary-debug", "numeric-sort-debug"}:
        return dict(
            status="not_run", method="pinned-image regression replay required", candidate_sha256=digest(canonical(item))
        )
    detail = {}
    if fam in {"resistor-divider", "energy-balance", "paired-measurements"}:
        detail = {
            "resistor-divider": {
                "units": "V",
                "assumptions": "ideal unloaded series divider",
                "method": "Ohm's law followed by the voltage drop across the second resistor",
                "boundary": "positive resistance",
            },
            "energy-balance": {
                "units": "J",
                "assumptions": "constant power, zero heat loss",
                "method": "sum one second of power for each elapsed second",
                "boundary": "nonnegative duration",
            },
            "paired-measurements": {
                "units": "K",
                "assumptions": "six equally weighted readings",
                "method": "exact rational sum from three baseline readings plus offsets",
                "boundary": "all six observations present",
            },
        }[fam]
        detail["tolerance"] = 0
    if fam == "evidence-comparison":
        detail = dict(
            source_id=f"trial-{a}",
            quoted_span=p["passage"],
            span_present=p["passage"] in item["prompt"],
            claim_check="parse the identified trial's valid-sample count and match the cited answer",
        )
    return dict(
        status="pass" if expected == item["answer"] else "fail",
        reference=expected,
        details=detail,
        method=f"independent_{fam}_reference_v1",
        candidate_sha256=digest(canonical(item)),
    )


def verify_binding(item: dict, evidence: dict, images: dict) -> None:
    if evidence.get("candidate_sha256") != digest(canonical(item)):
        raise ValueError("candidate evidence mismatch")
    if evidence.get("method") != "isolated_base_build_fix":
        if item["synthetic"] and evidence != check(item):
            raise ValueError("deterministic evidence mismatch")
        return
    p = item["parameters"]
    python = p["language"] == "python"
    image = images["python" if python else "node"]
    filename = "program.py" if python else "program.cjs"
    cmd = "python -I program.py" if python else "node program.cjs"
    syntax = "python -I -m py_compile program.py" if python else "node --check program.cjs"
    if (
        evidence["revision"] != item["template_sha256"]
        or evidence["test_sha256"] != digest(p["tests"].encode())
        or evidence["patch_sha256"] != digest(canonical([p["base"], p["fixed"]]))
    ):
        raise ValueError("revision, patch or tests changed")
    runs = evidence["runs"]
    for label, report in runs.items():
        if label not in {"base", "build", "fix"}:
            raise ValueError("unknown verification step")
        source = p["base" if label == "base" else "fixed"] + p["tests"]
        tree = digest(json.dumps({filename: digest(source.encode())}, sort_keys=True).encode())
        if (
            report["tree_sha256"] != tree
            or report["image"] != image
            or report["command"] != (syntax if label == "build" else cmd)
            or report["network_enabled"] is not False
            or report["source_mount_read_only"] is not True
        ):
            raise ValueError("execution binding mismatch")
    passing = [runs.get(k, {}).get("exit_code") for k in ("base", "build", "fix")] == [1, 0, 0]
    if passing and not all(r.get("worker_limits_available") is True for r in runs.values()):
        raise ValueError("resource limits missing")
    if passing != (evidence["status"] == "pass"):
        raise ValueError("execution result mismatch")


def replay(item: dict, images: dict, timeout: int) -> dict:
    """Run identical assertions against base and fix, and a separate syntax check."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from .sandbox import verify_in_docker

    p = item["parameters"]
    python = p["language"] == "python"
    filename = "program.py" if python else "program.cjs"
    image = images["python" if python else "node"]
    syntax = "python -I -m py_compile program.py" if python else "node --check program.cjs"
    command = "python -I program.py" if python else "node program.cjs"
    runs = {}
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for label, source, cmd in (
            ("base", p["base"], command),
            ("build", p["fixed"], syntax),
            ("fix", p["fixed"], command),
        ):
            (root / filename).write_text(source + p["tests"])
            runs[label] = verify_in_docker(root, image, cmd, timeout_seconds=timeout)
            if runs[label]["exit_code"] in {124, 125, 126, 127}:
                break
    if len(runs) != 3:
        status = "not_run" if runs["base"]["exit_code"] == 125 else "inconclusive"
    else:
        status = "pass" if [runs[k]["exit_code"] for k in ("base", "build", "fix")] == [1, 0, 0] else "fail"
    return dict(
        status=status,
        candidate_sha256=digest(canonical(item)),
        revision=item["template_sha256"],
        test_sha256=digest(p["tests"].encode()),
        patch_sha256=digest(canonical([p["base"], p["fixed"]])),
        method="isolated_base_build_fix",
        runs=runs,
    )
