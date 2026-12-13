"""Validate the main agent's DAG and merge bounded, independently owned patches."""
from __future__ import annotations

import hashlib
import json
import re
from graphlib import CycleError, TopologicalSorter

from app.factory.builds import MAX_SOURCE_BYTES, MAX_SOURCE_FILES, MAX_SOURCE_FILE_BYTES
from app.sandbox.workspace import safe_relative_path, validate_files

IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}\Z")
PLATFORMS = {"web", "android", "ios", "macos", "windows"}


def digest(data: dict) -> str:
    canonical = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _strings(values, limit: int, chars: int) -> bool:
    return isinstance(values, list) and len(values) <= limit and all(
        isinstance(s, str) and 0 < len(s.strip()) <= chars for s in values)


def file_path(path: str) -> str:
    safe_relative_path(path)
    if any(part.lower() == ".git" for part in path.split("/")):
        raise ValueError("reserved_file_path")
    return path


def validate_plan(plan: dict) -> tuple[dict, list[str]]:
    if not isinstance(plan, dict) or len(json.dumps(plan, allow_nan=False).encode()) > 512_000:
        raise ValueError("invalid_plan")
    tasks = plan.get("tasks")
    if not isinstance(tasks, list) or not 1 <= len(tasks) <= 100:
        raise ValueError("invalid_task_count")
    specs = {}
    owners = set()
    for task in tasks:
        if not isinstance(task, dict):
            raise ValueError("invalid_task")
        key = task.get("id")
        if not isinstance(key, str) or not IDENTIFIER.fullmatch(key) or key in specs:
            raise ValueError("invalid_task_id")
        if not isinstance(task.get("role"), str) or not IDENTIFIER.fullmatch(task["role"]):
            raise ValueError("invalid_role")
        if not _strings([task.get("description")], 1, 12000) or not _strings(task.get("acceptance"), 40, 2000) or not task["acceptance"]:
            raise ValueError("missing_task_specification")
        if not _strings(task.get("dependencies"), 100, 80) or not _strings(task.get("paths"), 128, 1024):
            raise ValueError("invalid_task_inputs")
        if len(set(task["dependencies"])) != len(task["dependencies"]):
            raise ValueError("duplicate_dependency")
        priority = task.get("priority", 0)
        if type(priority) is not int or abs(priority) > 1000:
            raise ValueError("invalid_priority")
        for path in task["paths"]:
            folded = file_path(path).casefold()
            if folded in owners:
                raise ValueError("overlapping_file_ownership")
            owners.add(folded)
        specs[key] = {**task, "priority": priority}
    if len(owners) > MAX_SOURCE_FILES:
        raise ValueError("workspace_quota")
    for spec in specs.values():
        if not set(spec["dependencies"]).issubset(specs):
            raise ValueError("unknown_dependency")
    try:
        order = list(TopologicalSorter({key: spec["dependencies"] for key, spec in specs.items()}).static_order())
    except CycleError:
        raise ValueError("cyclic_dependencies") from None
    if any("/".join(path.split("/")[:n]) in owners for path in owners for n in range(1, len(path.split("/")))):
        raise ValueError("conflicting_file_tree")
    if not isinstance(plan.get("prd"), str) or not plan["prd"].strip() or not _strings(plan.get("features"), 200, 4000):
        raise ValueError("invalid_requirements")
    if not isinstance(plan.get("architecture"), str) or not _strings(plan.get("stack"), 100, 2000):
        raise ValueError("invalid_architecture")
    return {**plan, "tasks": [specs[k] for k in order]}, order


def validated_patch(spec: dict, result: dict) -> dict:
    if not isinstance(result, dict):
        raise ValueError("invalid_task_result")
    files = validate_files(result.get("files", {}), max_bytes=2_000_000, max_files=128, max_file_bytes=500_000)
    if files.keys() != set(spec["paths"]):
        raise ValueError("file_ownership_or_deliverable_mismatch")
    if not isinstance(result.get("summary"), str) or len(result["summary"]) > 12000:
        raise ValueError("invalid_task_summary")
    if not _strings(result.get("issues", []), 50, 2000):
        raise ValueError("invalid_task_issues")
    if len(json.dumps(result, allow_nan=False).encode()) > 2_500_000:
        raise ValueError("workspace_quota")
    return {**result, "files": files}


def integrate(tasks: list) -> dict[str, str]:
    files: dict[str, str] = {}
    owned = set()
    for task in sorted(tasks, key=lambda item: item.key):
        patch = validated_patch(task.spec, task.result)["files"]
        for path, content in patch.items():
            if file_path(path).casefold() in owned:
                raise ValueError("conflicting_artifact")
            owned.add(path.casefold())
            files[path] = content
    if not files:
        raise ValueError("no_source_files")
    return validate_files(files, max_bytes=MAX_SOURCE_BYTES, max_files=MAX_SOURCE_FILES,
                          max_file_bytes=MAX_SOURCE_FILE_BYTES)


def verification_passed(result: dict, platforms: list[str]) -> bool:
    checks, builds = result.get("checks"), result.get("builds")
    if result.get("passed") is not True or not isinstance(checks, list) or not checks:
        return False
    if any(not isinstance(c, dict) or c.get("status") != "passed" for c in checks):
        return False
    if not isinstance(builds, list) or any(not isinstance(b, dict) for b in builds):
        return False
    # A second (possibly failing) receipt must not be hidden by a passing one.
    return (bool(platforms) and len(builds) == len(platforms)
            and all(b.get("status") == "passed" and b.get("platform") in platforms for b in builds)
            and {b["platform"] for b in builds} == set(platforms))
