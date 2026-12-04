"""Fail CI when tracked files contain recognizable live credential formats."""
from __future__ import annotations

import re
import subprocess
import sys
import argparse
from pathlib import Path

PATTERNS = (
    re.compile(rb"AKIA[0-9A-Z]{16}"),
    re.compile(rb"github_pat_[A-Za-z0-9_]{30,}"),
    re.compile(rb"gh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(rb"sk-[A-Za-z0-9]{32,}"),
)


def scan_tracked_files() -> list[str]:
    paths = subprocess.run(["git", "ls-files", "-z"], check=True, capture_output=True).stdout
    findings = []
    for raw_path in paths.split(b"\0"):
        if not raw_path:
            continue
        path = Path(raw_path.decode("utf-8", errors="surrogateescape"))
        try:
            contents = path.read_bytes()
        except OSError:
            continue
        for line_number, line in enumerate(contents.splitlines(), start=1):
            if any(pattern.search(line) for pattern in PATTERNS):
                findings.append(f"{path}:{line_number}")
    return findings


def scan_history() -> int:
    """Scan patch text for credential formats without printing matched values."""
    process = subprocess.Popen(
        ["git", "log", "--all", "--format=", "--patch", "--no-ext-diff", "--no-color"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert process.stdout is not None
    matches = 0
    for line in process.stdout:
        matches += sum(pattern.search(line) is not None for pattern in PATTERNS)
    status = process.wait()
    if status:
        raise RuntimeError("Could not scan Git history.")
    return matches


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan tracked files and optionally reachable Git history.")
    parser.add_argument("--history", action="store_true", help="Scan patch content for every local ref")
    args = parser.parse_args()
    findings = scan_tracked_files()
    history_matches = scan_history() if args.history else 0
    if findings or history_matches:
        print("Possible credentials found (matched values were withheld):", file=sys.stderr)
        for finding in findings:
            print(finding, file=sys.stderr)
        if history_matches:
            print(f"Git history: {history_matches} pattern match(es)", file=sys.stderr)
        return 1
    scope = "tracked files and Git history" if args.history else "tracked files"
    print(f"No common credential formats found in {scope}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
