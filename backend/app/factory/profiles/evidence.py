"""Check the measurements behind a TypeScript + Python web build receipt."""
from __future__ import annotations

import re

from app.factory import repair
from app.factory.builds import distribution
from app.factory.graph import digest
from app.factory.models import FactoryAttempt
from app.factory.profiles import registry
from app.sandbox.checks import COUNT_FIELDS


def complete_suite(counts: dict) -> bool:
    return (
        isinstance(counts, dict) and counts.get("status") == "pass"
        and all(type(counts.get(key)) is int for key in COUNT_FIELDS)
        and 0 < counts["total"] == counts["passed"] <= 100_000
        and not any(counts[key] for key in COUNT_FIELDS[2:])
    )


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError("invalid_verification_result")


def validate(files: dict, receipt: dict, web: dict, revision: int, *, publishing: bool,
             baseline: dict | None = None) -> None:
    """At publication use operator pins. On replay compare against the recorded IDs.

    A remote platform can fail while the web distribution remains available.
    Require each local measurement exactly once, independent of those other targets.
    """
    resolved = registry.validate(files)
    profiles = (registry.NODE, registry.PDF if resolved.pdf else registry.PYTHON)
    _require(web.get("status") == "passed" and web.get("provider") == "profiles")
    _require(type(web.get("revision")) is int and web["revision"] == revision)
    _require(web.get("source_sha256") == receipt["source_sha256"])
    _require([b for b in receipt["builds"] if b.get("platform") == "web"] == [web])
    checks = {row["name"]: row for row in receipt["checks"]}
    _require(len(checks) == len(receipt["checks"]))
    required = {"Source package", "Dependency policy", "Security scan", "Static analysis"}
    required.update(stage.name for profile in profiles for stage in profile.stages)
    if baseline or "Regression protection" in checks:
        required.add("Regression protection")
    _require(all(checks.get(name, {}).get("status") == "passed" and "error" not in checks[name]
                 for name in required))
    if "Regression protection" in required:
        proof = checks["Regression protection"]
        _require(proof.get("tests_sha256") == repair.test_fingerprint(files))
        _require(isinstance(proof.get("failed_sha256"), str) and bool(re.fullmatch("[0-9a-f]{64}", proof["failed_sha256"])))
        _require(proof["failed_sha256"] != receipt["source_sha256"])
        if baseline:
            _require(proof["failed_sha256"] == baseline["failed_sha256"])
    images = web.get("images")
    _require(isinstance(images, dict) and set(images) == {p.selector for p in profiles})
    if publishing:
        _require(images == {p.selector: p.image_id() for p in profiles})
    _require(checks["Dependency policy"].get("dependencies") == resolved.provenance())
    for profile in profiles:
        image = images[profile.selector]
        _require(isinstance(image, str) and bool(re.fullmatch("sha256:[0-9a-f]{64}", image)))
        for stage in profile.stages:
            row = checks[stage.name]
            resources = row.get("resources", {})
            _require(row.get("profile") == profile.selector and row.get("command") == list(stage.command))
            _require(type(row.get("exit_code")) is int and row["exit_code"] == 0)
            _require(isinstance(resources, dict) and resources.get("image_id") == image and not resources.get("oom_killed"))
            if stage.mode in ("tests", "review"):
                _require(complete_suite(row.get("counts")))
        compiler = checks[profile.stages[0].name]
        _require(compiler.get("compiler") == profile.compiler and compiler.get("diagnostics") == [])

    scanned = checks["Static analysis"].get("files")
    _require(type(scanned) is int and scanned > 0)
    http = checks["HTTP startup"]
    _require(http.get("observed_http") == 200 and http.get("api_status") == 200)
    _require(type(http.get("startup_ms")) is int and 0 <= http["startup_ms"] <= 10_000)
    _require(http.get("asset_sha256") == checks["TypeScript compilation"].get("output_sha256") == web["asset_sha256"])


def saved_web(attempt: FactoryAttempt) -> bool:
    """Fail closed on missing, substituted or damaged archived measurements."""
    try:
        result = attempt.result
        receipt = result["receipt"]
        web, = [b for b in receipt["builds"] if b["platform"] == "web"]
        _require(web["attempt_id"] == attempt.id and digest(result["snapshot"]) == attempt.digest)
        # Older receipts predate the checksum. Still validate their measurements.
        if "receipt_sha256" in result:
            _require(digest(receipt) == result["receipt_sha256"])
        else:
            # Legacy receipts have no aggregate checksum covering compiled bytes.
            distribution(web, result["snapshot"])
        validate(result["snapshot"], receipt, web, attempt.revision, publishing=False)
        return True
    except (AttributeError, KeyError, TypeError, ValueError):
        return False
