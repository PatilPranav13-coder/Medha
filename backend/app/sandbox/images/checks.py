"""Read-only Python image helper; candidate output never supplies test counts.

Imported only by its trusted unit tests or executed inside the candidate image.
The -I/-S entry point imports stdlib unittest before adding workspace imports.
Deliberate in-process monkeypatching remains outside this measurement's guarantee.
"""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

PROTOCOL = "medha_checks_v1"
RUFF = "/usr/local/bin/ruff"
COUNTS = ("total", "passed", "failed", "errors", "skipped", "expected_failures",
          "unexpected_successes", "cancelled", "todo")


def status(counts):
    if any(counts[key] for key in ("failed", "errors", "unexpected_successes", "cancelled")):
        return "fail"
    return "pass" if counts["passed"] > 0 else "inconclusive"


class MeasuredResult(unittest.TestResult):
    def __init__(self):
        super().__init__()
        self.successes = 0

    def addSuccess(self, test):
        self.successes += 1
        super().addSuccess(test)


def summarize_result(result, extra_errors=0):
    counts = {"total": result.testsRun, "passed": result.successes, "failed": len(result.failures),
              "errors": len(result.errors) + extra_errors, "skipped": len(result.skipped),
              "expected_failures": len(result.expectedFailures), "unexpected_successes": len(result.unexpectedSuccesses),
              "cancelled": 0, "todo": 0}
    return {**counts, "status": status(counts)}


def failure_diagnostics(result, maximum=8192):
    output = bytearray()
    # unittest already rendered the tracebacks. Do not call a candidate's id()
    # or repr() method merely to construct diagnostics.
    for _test, trace in (result.failures[:4] + result.errors[:4])[:4]:
        if not isinstance(trace, str):
            continue
        excerpt = ("\n[unittest failure]\n" + trace[:maximum]).encode("utf-8", errors="replace")
        output.extend(excerpt[:maximum - len(output)])
        if len(output) >= maximum:
            break
    return bytes(output)


def workspace_path(path, *, directory=False):
    if directory and path == ".":
        return "/workspace"
    if (not isinstance(path, str) or not 1 <= len(path) <= 1024 or path.startswith(("/", "-"))
            or "\\" in path or ":" in path or any(ord(char) < 32 for char in path)
            or any(part in {"", ".", ".."} for part in path.split("/"))):
        raise ValueError("invalid_path")
    candidate = Path("/workspace") / path
    if not candidate.resolve().is_relative_to(Path("/workspace")):
        raise ValueError("invalid_path")
    return str(candidate)


def discovery_options(command):
    if not isinstance(command, list) or command[:4] != ["python", "-m", "unittest", "discover"]:
        raise ValueError("invalid_command")
    options = {"-s": ".", "-t": ".", "-p": "test*.py"}
    seen = set()
    index = 4
    while index < len(command):
        key = command[index]
        if key in seen:
            raise ValueError("invalid_command")
        seen.add(key)
        if key in {"-v", "-q"}:
            index += 1
            continue
        if key not in options or index + 1 >= len(command) or not isinstance(command[index + 1], str):
            raise ValueError("invalid_command")
        options[key] = command[index + 1]
        index += 2
    if not re.fullmatch(r"[A-Za-z0-9_.*? -]{1,100}", options["-p"]):
        raise ValueError("invalid_command")
    return {"start_dir": workspace_path(options["-s"], directory=True), "pattern": options["-p"],
            "top_level_dir": workspace_path(options["-t"], directory=True)}


def lint_files(mode, files):
    if mode == "tests":
        return {"status": "inconclusive", "tool": "not_requested", "version": None, "checked_files": 0, "exit_code": None}
    paths = [workspace_path(path) for path in files if path.endswith(".py")]
    result = {"status": "inconclusive", "tool": "ruff", "version": None, "checked_files": len(paths), "exit_code": None}
    if not paths:
        return result
    try:
        version = subprocess.run([RUFF, "--version"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 check=False, timeout=3).stdout
        if version.strip() != b"ruff 0.17.6":
            return result
        result["version"] = "0.17.6"
        # Explicit files, isolated configuration and ignored noqa directives prevent
        # candidate configuration from disabling the reviewed lint selection.
        checked = subprocess.run([RUFF, "check", "--isolated", "--no-cache", "--ignore-noqa",
                                  "--select", "E4,E7,E9,F", "--", *paths],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False, timeout=30)
        result["exit_code"] = checked.returncode
        result["status"] = "pass" if checked.returncode == 0 else "fail" if checked.returncode == 1 else "inconclusive"
    except (OSError, subprocess.TimeoutExpired):
        pass
    return result


def main(argv):
    if len(argv) != 4 or argv[1] not in {"tests", "review"}:
        return 79
    mode = argv[1]
    try:
        command, files = json.loads(argv[2]), json.loads(argv[3])
        if (not isinstance(files, list) or len(files) > 128
                or any(not isinstance(path, str) for path in files)):
            return 79
        options = discovery_options(command)
        for path in files:
            workspace_path(path)
    except (ValueError, TypeError):
        return 79
    protocol_fd = os.dup(1)
    os.set_inheritable(protocol_fd, False)
    os.dup2(2, 1)
    emit, encode = os.write, json.dumps
    # Perform the reviewed static checker before any candidate module is loaded.
    lint = lint_files(mode, files)
    result = MeasuredResult()
    extra_errors = 0
    try:
        suite = unittest.TestLoader().discover(**options)
        suite.run(result)
    except BaseException:
        extra_errors += 1
    tests = summarize_result(result, extra_errors)
    diagnostic = failure_diagnostics(result)
    if diagnostic:
        emit(2, diagnostic)
    record = {"protocol": PROTOCOL, "mode": mode, "language": "python", "tests": tests, "lint": lint,
              "limitations": ["Candidate stdout and stderr are combined as untrusted diagnostic output.",
                              "Python test machinery runs with candidate imports; hostile in-process tampering is not excluded."]}
    payload = encode(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(payload) > 16_384:
        return 79
    try:
        emit(protocol_fd, payload)
    finally:
        os.close(protocol_fd)
    return 1 if tests["status"] == "fail" or lint["status"] == "fail" else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
