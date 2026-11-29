"""Strict measurements from the image helper, never from candidate stdout.

These records establish the measured test/lint boundary. They are not a proof
against candidate code deliberately tampering with its own runtime/test hooks.
"""
from __future__ import annotations

import json

PROTOCOL = "medha_checks_v1"
PROTOCOL_MAX_BYTES = 16_384
COUNT_FIELDS = ("total", "passed", "failed", "errors", "skipped", "expected_failures",
                "unexpected_successes", "cancelled", "todo")
STATUSES = frozenset({"pass", "fail", "inconclusive"})


def test_status(counts: dict) -> str:
    if any(counts[key] for key in ("failed", "errors", "unexpected_successes", "cancelled")):
        return "fail"
    return "pass" if counts["passed"] > 0 else "inconclusive"


def validate_checks(value, language: str, mode: str) -> dict:
    if (not isinstance(value, dict) or set(value) != {"protocol", "mode", "language", "tests", "lint", "limitations"}
            or value["protocol"] != PROTOCOL or value["mode"] != mode or value["language"] != language
            or mode not in {"tests", "review"} or language not in {"python", "node"}):
        raise ValueError("sandbox_check_protocol_error")
    tests = value["tests"]
    if (not isinstance(tests, dict) or set(tests) != {*COUNT_FIELDS, "status"}
            or any(type(tests[key]) is not int or not 0 <= tests[key] <= 100_000 for key in COUNT_FIELDS)
            # A skipped class/module fixture may be counted without starting a
            # test (unittest reports testsRun=0, skipped=1 in that case).
            or tests["passed"] + tests["expected_failures"]
                + tests["unexpected_successes"] + tests["todo"] > tests["total"]
            or tests["status"] != test_status(tests)):
        raise ValueError("sandbox_check_protocol_error")
    lint = value["lint"]
    if (not isinstance(lint, dict) or set(lint) != {"status", "tool", "version", "checked_files", "exit_code"}
            or lint["status"] not in STATUSES or type(lint["checked_files"]) is not int
            or not 0 <= lint["checked_files"] <= 128
            or lint["version"] is not None and (not isinstance(lint["version"], str) or len(lint["version"]) > 64)
            or lint["exit_code"] is not None and (type(lint["exit_code"]) is not int or not -255 <= lint["exit_code"] <= 255)):
        raise ValueError("sandbox_check_protocol_error")
    if mode == "tests":
        expected = {"status": "inconclusive", "tool": "not_requested", "version": None, "checked_files": 0, "exit_code": None}
        if lint != expected:
            raise ValueError("sandbox_check_protocol_error")
    else:
        expected_tool = "ruff" if language == "python" else "node_check"
        if lint["tool"] != expected_tool:
            raise ValueError("sandbox_check_protocol_error")
        status = "inconclusive"
        if lint["checked_files"] > 0:
            if language == "python" and lint["version"] == "0.17.6":
                status = "pass" if lint["exit_code"] == 0 else "fail" if lint["exit_code"] == 1 else "inconclusive"
            elif language == "node" and lint["exit_code"] is not None and lint["exit_code"] != 0:
                status = "fail"
        if lint["status"] != status:
            raise ValueError("sandbox_check_protocol_error")
    limitations = value["limitations"]
    if (not isinstance(limitations, list) or len(limitations) > 8
            or any(not isinstance(item, str) or not 1 <= len(item) <= 400 or "\x00" in item for item in limitations)):
        raise ValueError("sandbox_check_protocol_error")
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(encoded) > PROTOCOL_MAX_BYTES:
            raise ValueError()
        return json.loads(encoded)
    except (ValueError, TypeError, UnicodeError):
        raise ValueError("sandbox_check_protocol_error") from None


def decode_checks(payload: bytes, language: str, mode: str) -> dict:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError()
            result[key] = value
        return result

    def no_constants(_value):
        raise ValueError()

    try:
        if not isinstance(payload, bytes) or len(payload) > PROTOCOL_MAX_BYTES:
            raise ValueError()
        data = json.loads(payload.decode("utf-8"), object_pairs_hook=unique, parse_constant=no_constants)
        return validate_checks(data, language, mode)
    except (ValueError, TypeError, UnicodeError, RecursionError):
        raise ValueError("sandbox_check_protocol_error") from None
