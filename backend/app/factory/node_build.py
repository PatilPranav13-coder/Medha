"""Verification of a TypeScript application on the isolated factory builder."""
from __future__ import annotations

import json
import re
import time
from collections.abc import Callable

from app.core.config import settings
from app.factory.builds import BuildError, source_digest, source_zip
from app.factory.node_contract import NODE, build_manifest
from app.sandbox.checks import COUNT_FIELDS, test_status
from app.sandbox.runner import (
    NODE_WEB_IMAGE,
    DockerRunner,
    SandboxResult,
    SandboxRunner,
    node_web_image_id,
)

LIMITS = NODE.limits
_DIGEST = re.compile(r"[0-9a-f]{64}")
_VERSION = re.compile(r"(?:HeadlessChrome|Chrome|Chromium)/\d+(?:\.\d+){3}")
_OFFLINE = "Enable the isolated worker and provision its pinned Node web image and Docker resource limits."


async def node_web_health() -> dict:
    """Called on the builder. Never start a process in the public API."""
    image_id = node_web_image_id()
    ready = bool(image_id and settings.sandbox_enabled and
                 await DockerRunner(docker_host=settings.sandbox_docker_host).available("node_web", image_id=image_id))
    return {"available": ready, "image": NODE_WEB_IMAGE, "image_id": image_id,
            "detail": "The pinned image and Docker limits are available." if ready else _OFFLINE}


def _unique(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("ambiguous measurement")
    return result


def _record(result: SandboxResult, stage: str) -> dict:
    if (result.error_code or result.stdout_truncated or result.stderr_truncated or
            result.resource_use.get("oom_killed") or len(result.stdout) > LIMITS.max_output_bytes):
        return {}
    try:
        data = json.loads(result.stdout, object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        return {}
    if (not isinstance(data, dict) or data.get("stage") != stage or
            data.get("node") != "24.22.3" or data.get("typescript") != "5.9.3"):
        return {}
    return data


def _diagnostic(data: dict, files: dict[str, str]) -> tuple[str, list[dict]]:
    values = data.get("diagnostic")
    if isinstance(values, list) and len(values) == 4 and all(isinstance(v, str) for v in values):
        path, line, column, code = values
        if (path in files and re.fullmatch(r"TS[0-9]{3,6}", code) and
                all(re.fullmatch(r"[1-9][0-9]{0,6}", n) for n in (line, column))):
            location = {"path": path, "line": int(line), "column": int(column), "code": int(code[2:])}
            return f"{path}({line},{column}) {code}. Correct the TypeScript error and rebuild.", [location]
    return "TypeScript compilation did not yield a valid build measurement.", []


def _counts(data: dict) -> dict:
    counts = data.get("tests")
    if (isinstance(counts, dict) and set(counts) == {*COUNT_FIELDS, "status"}
            and all(type(counts[k]) is int and 0 <= counts[k] <= 100_000 for k in COUNT_FIELDS)
            and counts["status"] == test_status(counts)):
        return counts
    return {}


async def verify_node(files: dict[str, str], package: bytes,
                      runner: SandboxRunner | None = None, *,
                      progress: Callable[[str], None] | None = None) -> tuple[list[dict], dict]:
    """Recompile the original snapshot for each check to discard all test writes."""
    started = time.monotonic()
    checks: list[dict] = []
    image = node_web_image_id()

    def fail(name: str, detail: str, status: str = "failed", **metrics) -> tuple[list[dict], dict]:
        category = {"TypeScript compilation": "compilation", "Node tests": "tests",
                    "HTTP startup": "startup", "API health": "api", "Chromium interaction": "ui",
                    "Node web contract": "dependency"}.get(name, "resource")
        if status == "unavailable":
            category = "infrastructure"
        locations = metrics.pop("locations", [])
        if category in {"startup", "api", "ui"}:
            locations = [{"path": "index.html" if category == "ui" else "server.ts"}]
        checks.append({"name": name, "profile": NODE.selector, "status": status, "detail": detail,
                       "error": {"category": category, "locations": locations}, **metrics})
        return checks, {"platform": "web", "status": status, "detail": detail}

    if not image or (runner is None and not settings.sandbox_enabled):
        return fail("Node web worker", _OFFLINE, "unavailable")
    digest = source_digest(package)
    try:
        build_manifest(files, digest)
        if package != source_zip(files):
            raise BuildError("Source mismatch.")
    except BuildError:
        return fail("Node web contract", "The TypeScript project or its source digest did not match the contract.")
    runner = runner or DockerRunner(docker_host=settings.sandbox_docker_host)
    compiled = ""
    for stage in ("tests", "browser"):
        if progress:
            progress("TypeScript compilation" if stage == "tests" else "HTTP startup")
        result = await runner.run(NODE.runtime, files, [stage], LIMITS, discard_changes=True, image_id=image)
        metrics = {"exit_code": result.exit_code, "seconds": result.duration_seconds, "resources": result.resource_use}
        if (result.error_code in {"sandbox_unavailable", "sandbox_cleanup_failed", "cancelled",
                                 "sandbox_protocol_error", "sandbox_check_protocol_error"}
                or image != node_web_image_id() or result.resource_use.get("image_id") != image):
            return fail("Node web worker", _OFFLINE, "unavailable", **metrics)
        if result.error_code:
            reason = result.error_code if result.error_code in {
                "timeout", "cancelled", "output_limit", "sandbox_cleanup_failed",
            } else "execution error"
            return fail("Node web worker", f"The isolated {stage} stage reported {reason}.", **metrics)
        data = _record(result, stage)
        if not data:
            return fail("Node web worker", "The pinned worker returned incomplete measurements.", "unavailable", **metrics)
        duration = data.get("compile_ms")
        exit_code = data.get("compiler_exit")
        output_digest = data.get("output_sha256")
        if (type(exit_code) is not int or exit_code != 0 or type(duration) is not int
                or not 0 <= duration <= 20000 or not isinstance(output_digest, str)
                or not _DIGEST.fullmatch(output_digest) or (compiled and output_digest != compiled)):
            detail, locations = _diagnostic(data, files)
            return fail("TypeScript compilation", detail, locations=locations,
                        resources=result.resource_use, exit_code=exit_code if type(exit_code) is int else None)
        if stage == "tests":
            compiled = output_digest
            checks.append({"name": "TypeScript compilation", "profile": NODE.selector, "status": "passed",
                           "detail": "Strict TypeScript project compiled in the pinned build image.",
                           "compiler": "tsc", "version": data["typescript"], "command": "tsc -p tsconfig.json --pretty false",
                           "output_sha256": output_digest, "exit_code": 0, "seconds": duration / 1000})
            if progress:
                progress("Node tests")
            counts = _counts(data)
            if (result.exit_code != 0 or not counts or counts["status"] != "pass"
                    or counts["total"] != counts["passed"]
                    or any(counts[k] for k in COUNT_FIELDS if k not in {"passed", "total"})):
                return fail("Node tests", "Every declared node:test case must run and pass.", counts=counts, **metrics)
            checks.append({"name": "Node tests", "profile": NODE.selector, "status": "passed", "counts": counts,
                           "detail": f"{counts['passed']} tests passed.", **metrics})
        else:
            startup = data.get("startup_ms")
            if type(startup) is not int or not 0 <= startup <= 10000:
                return fail("HTTP startup", "Expected HTML at GET / on port 8080.", **metrics)
            checks.append({"name": "HTTP startup", "profile": NODE.selector, "status": "passed", "observed_http": 200,
                           "startup_ms": startup, "detail": "Received HTML at GET /."})
            if progress:
                progress("API health")
            if data.get("api") is not True:
                return fail("API health", 'Expected JSON {"ok":true} at GET /api/health.', **metrics)
            checks.append({"name": "API health", "profile": NODE.selector, "status": "passed", "observed_http": 200,
                           "detail": "Observed a successful JSON health response."})
            if progress:
                progress("Chromium interaction")
            browser = data.get("browser_version")
            if result.exit_code != 0 or not isinstance(browser, str) or not _VERSION.fullmatch(browser):
                # Allow only the observer's fixed labels into repair feedback.
                stage_name = data.get("browser_stage")
                if stage_name not in ("launch", "target", "navigation", "controls", "input", "result"):
                    stage_name = "unknown"
                signal = data.get("browser_signal")
                if signal not in ("SIGXFSZ", "SIGBUS", "SIGTRAP", "SIGABRT", "SIGSEGV", "SIGKILL"):
                    signal = "none"
                infrastructure = stage_name in ("launch", "target") or signal != "none"
                detail = f"Chromium check stopped at {stage_name} (signal {signal})."
                if not infrastructure:
                    detail += " Provide a titled page and a visible result change after a click."
                return fail("Chromium interaction", detail, "unavailable" if infrastructure else "failed", **metrics)
            checks.append({"name": "Chromium interaction", "profile": NODE.selector,
                           "status": "passed", "browser_version": browser,
                           "detail": "A browser click changed the visible result.", **metrics})
    return checks, {"platform": "web", "status": "passed", "provider": "local", "filename": "web-source.zip",
                    "images": {NODE.selector: image}, "image_id": image,
                    "sha256": digest, "source_sha256": digest, "size_bytes": len(package),
                    "duration_seconds": round(time.monotonic() - started, 3),
                    "detail": "Run npm ci --ignore-scripts, npm run build, then npm start."}
