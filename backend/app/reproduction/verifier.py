"""Offline source-binding checks for an already owned sandbox snapshot."""
from __future__ import annotations

from app.agent.service import content_hash
from app.agent.verify.types import VerificationContext, VerificationOutcome
from app.reproduction.contracts import (MAX_FILE_CHARACTERS, REQUIRED_PATHS, compare_paper_target,
                                       text_hash, validate_contract, validate_result)


def reproduction_check(context: VerificationContext, arguments: dict, contract: dict) -> VerificationOutcome:
    """Do not execute code or infer scientific truth from numerical agreement."""
    try:
        contract = validate_contract(contract)
        required = next(item["arguments"] for item in contract["required_criteria"]
                        if item["verifier"] == "reproduction_check")
        if arguments != required:
            raise ValueError()
    except (ValueError, TypeError, KeyError, StopIteration):
        return VerificationOutcome("inconclusive", "invalid_reproduction_contract",
                                   "The approved check does not match a valid frozen reproduction contract.")
    if context.candidate_hash != content_hash(context.candidate) or not context.workspace_hash:
        return VerificationOutcome("inconclusive", "stale_reproduction_context",
                                   "The candidate and owned workspace must have current content bindings.")
    observed = {}
    for path in REQUIRED_PATHS:
        text = context.files.get(path)
        if not isinstance(text, str) or len(text) > MAX_FILE_CHARACTERS:
            return VerificationOutcome("inconclusive", "reproduction_artifact_unavailable",
                                       "A complete required workspace file is unavailable for inspection.",
                                       {"path": path})
        try:
            digest = text_hash(text)
        except UnicodeError:
            return VerificationOutcome("fail", "invalid_reproduction_artifact",
                                       "A required artifact is not valid UTF-8 text.", {"path": path})
        if context.file_hashes.get(path) != digest:
            return VerificationOutcome("inconclusive", "stale_reproduction_context",
                                       "A required file does not match its recorded workspace read.", {"path": path})
        observed[path] = digest
    for path, expected in contract["seed_files"].items():
        if context.files[path] != expected:
            return VerificationOutcome("fail", "reproduction_source_changed",
                                       "The dataset, reviewed configuration or fixed tests were changed.",
                                       {"path": path, "expected_sha256": text_hash(expected),
                                        "observed_sha256": observed[path]})
    if not context.files["analysis.py"].strip():
        return VerificationOutcome("fail", "reproduction_analysis_missing",
                                   "The required analysis program is empty.", {"path": "analysis.py"})
    try:
        result = validate_result(contract, context.files["result.json"])
        comparison = compare_paper_target(contract, result)
    except (ValueError, TypeError, KeyError, ArithmeticError):
        return VerificationOutcome("fail", "invalid_reproduction_result",
                                   "The declared result fails the frozen structure, units or source bindings.",
                                   {"result_sha256": observed["result.json"]})
    return VerificationOutcome("pass", "reproduction_contract_pass",
        "The result preserves the approved source bindings and required result structure.",
        {"binding_sha256": contract["binding_sha256"], "files": observed,
         "paper_comparison": comparison, "scope": "source_binding_and_result_structure"},
        ("Independent numeric and actual sandbox test checks are separate required criteria.",
         "A matching published number does not establish scientific or methodological reproduction.",
         "Fixed tests are visible to candidate code and do not attest against hostile runtime tampering."))
