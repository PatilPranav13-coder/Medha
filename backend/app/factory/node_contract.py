"""Source contract for the isolated TypeScript server and Chromium worker."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from types import MappingProxyType

from app.factory.builds import MAX_SOURCE_FILES, BuildError, checked_files
from app.factory.profiles.registry import SERVER as NODE
from app.factory import repair
from app.factory.builds import source_zip


CONTRACT = (
    "Build a strict TypeScript 5.9.3 Node 24 application with built-in modules and no external assets. "
    "Use CommonJS, Node16 resolution, ES2022, esModuleInterop. Ship server.ts with node:http "
    "on 127.0.0.1:8080. Serve index.html from the project root at GET / with a title. "
    "GET /api/health returns JSON {\"ok\":true}. Make the main application action a visible "
    "button[data-medha-action] that updates visible text in [data-medha-result] using real app data. "
    "Include functional tests/*.test.ts using node:test and node:assert/strict. Never assign or write "
    "package.json, package-lock.json, tsconfig.json, node_modules or dist. The worker provides them."
)
MANAGED = MappingProxyType({
    "package.json": "node-package.json",
    "package-lock.json": "node-lock.json",
    "tsconfig.json": "node-tsconfig.json",
})


def managed_files() -> dict[str, str]:
    # Pin the bytes independently of the OS used to build the distribution.
    return {target: Path(__file__).with_name(name).read_text(encoding="utf-8")
            for target, name in MANAGED.items()}


def _reserved(path: str) -> bool:
    parts = path.casefold().split("/")
    return any(part in {"node_modules", "dist", ".npmrc", ".yarnrc", "npm-shrinkwrap.json", "yarn.lock",
                        "pnpm-lock.yaml", "bun.lock", "bun.lockb", *MANAGED} for part in parts)


def check_node_paths(paths: set[str]) -> None:
    if len(paths) + len(MANAGED) > MAX_SOURCE_FILES or any(_reserved(path) for path in paths):
        raise BuildError("Leave room for three worker-owned files and omit package, install and build paths.")
    if (not {"server.ts", "index.html"} <= paths
            or not any(re.fullmatch(r"tests/[A-Za-z0-9_.-]+\.test\.ts", path) for path in paths)):
        raise BuildError("The Node plan requires server.ts, index.html and tests/*.test.ts.")



def prepare(files: dict[str, str]) -> dict[str, str]:
    check_node_paths(set(files))
    return checked_files({**files, **managed_files()})


def build_manifest(files: dict[str, str], digest: str) -> dict:
    """Compare exact bytes so duplicate keys, new install hooks and altered transitive packages fail."""
    check_node_paths(set(files) - MANAGED.keys())
    if any(files.get(path) != content for path, content in managed_files().items()):
        raise BuildError("Rebuild with the reviewed package manifest, lock and compiler configuration.")
    locked = json.loads(files["package-lock.json"])["packages"]
    dependencies = [{"name": path.removeprefix("node_modules/"), "version": item["version"],
                     "integrity": item["integrity"], "resolved": item["resolved"]}
                    for path, item in locked.items() if path]
    return {"schema": 1, "runtime": NODE.name, "version": NODE.version, "entrypoint": "server.ts",
            "dependencies": dependencies, "source_sha256": digest, "required_checks": [s.name for s in NODE.stages],
            "network": NODE.network, "image": NODE.image,
            "files": [{"path": path, "sha256": hashlib.sha256(body.encode()).hexdigest()}
                      for path, body in sorted(files.items())]}


def verify_receipt(files: dict[str, str], result: dict, web: dict, revision: int, guard: dict) -> None:
    """Only the builder may confirm execution. Never trust status text or a stale click."""
    source = result["source_sha256"]
    expected = build_manifest(files, source)
    stages = {s.name for s in NODE.stages}
    required = stages | {"Source package", "Dependency policy"}
    passed = {row["name"]: row for row in result["checks"] if row["status"] == "passed"}
    pin = NODE.image_id()
    if (not required <= passed.keys() or web.get("provider") != "local"
            or web.get("source_sha256") != source or web.get("sha256") != source
            or web.get("size_bytes") != len(source_zip(files)) or web.get("revision") != revision
            or web.get("images") != {NODE.selector: pin} or result.get("manifest") != expected
            or passed["Dependency policy"].get("dependencies") != expected["dependencies"]
            or any(passed[name].get("profile") != NODE.selector for name in stages)):
        raise ValueError("invalid_verification_result")
    if guard and (repair.violation(guard, files, source)
                  or passed.get("Regression protection", {}).get("tests_sha256") != guard["tests_sha256"]):
        raise ValueError("invalid_verification_result")
    compile_stage = passed["TypeScript compilation"]
    tests = passed["Node tests"]
    counts = tests.get("counts", {})
    browser = passed["Chromium interaction"]
    if (any(row.get("exit_code") != 0 or row.get("resources", {}).get("image_id") != pin
            for row in (tests, browser))
            or compile_stage.get("exit_code") != 0
            or not re.fullmatch("[0-9a-f]{64}", compile_stage.get("output_sha256", ""))
            or counts.get("status") != "pass" or not counts.get("total") or counts["total"] != counts.get("passed")
            or passed["HTTP startup"].get("observed_http") != 200 or passed["API health"].get("observed_http") != 200
            or not browser.get("browser_version")):
        raise ValueError("invalid_verification_result")
