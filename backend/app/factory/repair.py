"""Bind automatic repairs to the failing project and its original regression tests."""
from __future__ import annotations

import re

from app.factory.graph import digest

CAUSES = {
    "compilation": "Review the compiler code at the indicated source location.",
    "syntax": "Correct the syntax at or just before the reported location.",
    "dependency": "Restore exact approved pins and remove custom installers.",
    "tests": "Compare the failing assertion with the implementation and its inputs.",
    "security": "Review the selected security rules before attempting startup.",
    "startup": "Check the entry point, port, page title and compiled script URL.",
    "api": "Check the status, media type and JSON returned by the API.",
    "database": "Check schema initialisation and the transaction surrounding the failed operation.",
    "ui": "Check the client rendering and the served bytes against the compiler output.",
    "resource": "Check for excessive work or output within the stage limits.",
    "regression": "Restore the original tests. Change the implementation or request an owner revision.",
}
TS_HINTS = {2322: "Check the assigned value against its declared type.",
            2339: "Check that the referenced property exists on this value.",
            2304: "Check the name, its declaration and scope.",
            2345: "Compare the argument type with the function signature."}


def test_fingerprint(files: dict[str, str]) -> str:
    return digest({p: v for p, v in files.items() if p.casefold().startswith("tests/")})


def guard(files: dict[str, str], plan: dict, previous: dict, sha256: str) -> dict:
    prior = previous.get("repair_guard")
    if prior:
        return {**prior, "failed_sha256": sha256}
    return {"failed_sha256": sha256, "tests_sha256": test_fingerprint(files),
            "ownership": {path: task["id"] for task in plan["tasks"] for path in task["paths"]}}


def validate_replan(plan: dict, baseline: dict) -> None:
    if not baseline:
        return
    owners = {path: task["id"] for task in plan["tasks"] for path in task["paths"]}
    if owners != baseline["ownership"] or not plan.get("repair_tasks"):
        raise ValueError("Retain original file assignments and select at least one repair task.")


def violation(baseline: dict, files: dict[str, str], sha256: str) -> str | None:
    if not baseline:
        return None
    if test_fingerprint(files) != baseline["tests_sha256"]:
        return "The automatic repair changed regression tests. Restore them or request an owner revision."
    if sha256 == baseline["failed_sha256"]:
        return "The repair returned the failing source unchanged."
    return None


def test_failure(stderr: str, files: dict[str, str], language: str) -> dict:
    """Untrusted hints only. Never retain free-form stack traces or assertion payloads."""
    category = "ui" if language == "node" else "tests"
    if language == "python" and re.search(r"(?m)^sqlite3\.(?:Operational|Integrity|Database)Error:", stderr):
        category = "database"
    locations = []
    for match in re.finditer(r'/workspace/([a-zA-Z0-9_./ -]{1,200})(?:", line |:)(\d{1,6})', stderr[:8192]):
        path, number = match.groups()
        if path in files:
            locations.append({"path": path, "line": int(number)})
    return {"category": category, "locations": locations[-4:], "origin": "untrusted_test_diagnostic"}


def diagnose(result: dict, plan: dict) -> None:
    owners = {path: t["id"] for t in plan["tasks"] for path in t["paths"]}
    for row in result.get("checks", []):
        error = row.get("error")
        if row.get("status") != "failed" or not error:
            continue
        category = error.get("category")
        locations = error.get("locations", [])
        hint = CAUSES.get(category, "Review the failed check before resubmission.")
        if category == "compilation" and locations:
            hint = TS_HINTS.get(locations[0].get("code"), hint)
        paths = {loc["path"] for loc in locations}
        if category in {"api", "startup"}:
            paths.update(("server.ts", "server.py"))
        elif category == "ui":
            paths.update(("client.ts", "index.html"))
        elif category == "dependency":
            paths.update(("requirements.txt", "pyproject.toml"))
        error.update(hint=hint, owners=sorted({owners[p] for p in paths if p in owners}))


def excerpts(workspace: dict[str, str], errors: list[dict]) -> list[dict]:
    """Expose only bounded source context already owned by this specialist."""
    selected = []
    for error in errors:
        for location in error.get("locations", []):
            path, line = location.get("path"), location.get("line")
            if path not in workspace or type(line) is not int or line < 1:
                continue
            lines = workspace[path].splitlines()
            if line > len(lines):
                continue
            start = max(0, line - 3)
            selected.append({"path": path, "first_line": start + 1,
                             "source": "\n".join(lines[start:line + 2])[:800]})
            if len(selected) == 2:
                return selected
    return selected
