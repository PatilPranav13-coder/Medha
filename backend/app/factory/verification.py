"""Verify an immutable integrated source snapshot on isolated build workers."""
from __future__ import annotations

import asyncio
import json
import time
import tomllib
from pathlib import Path

import httpx

from app.core.config import settings
from app.factory.builds import BuildError, Endpoint, PLATFORMS, remote_build, source_digest, source_zip
from app.sandbox.runner import DockerRunner, SandboxLimits, SandboxRunner


def check(name: str, status: str, detail: str, **measurements) -> dict:
    return {"name": name, "status": status, "detail": detail, **measurements}


def _portable_project(files: dict[str, str]) -> str | None:
    if "server.py" not in files:
        return "The portable web runner requires server.py as its entry point."
    if "tests/__init__.py" not in files or not any(
            path.startswith("tests/") and Path(path).match("test_*.py") for path in files):
        return "Add tests/__init__.py and functional unittest cases in tests/test_*.py."
    deps = files.get("requirements.txt", "").splitlines()
    if any(line.partition("#")[0].strip() for line in deps):
        return "The offline web runner supports Python standard-library applications."
    if "pyproject.toml" in files:
        try:
            manifest = tomllib.loads(files["pyproject.toml"])
        except (ValueError, RecursionError):
            return "Invalid pyproject.toml."
        project = manifest.get("project", {})
        if not isinstance(project, dict) or project.get("dependencies") or project.get("dynamic"):
            return "A declared or dynamic runtime dependency requires a configured build worker."
    return None


def _run_failure(error_code: str | None) -> tuple[str, str]:
    if error_code == "sandbox_unavailable":
        return "unavailable", "The pinned Linux sandbox image and enforced Docker cgroups are required."
    if error_code:
        return "failed", f"The isolated worker reported {error_code}."
    return "failed", "The isolated command exited unsuccessfully."


async def _verify_web(files: dict[str, str], package: bytes, runner: SandboxRunner | None):
    issue = _portable_project(files)
    if issue:
        return [check("Web project contract", "failed", issue)], {"platform": "web", "status": "failed", "detail": issue}
    if runner is None and not settings.sandbox_enabled:
        detail = "Enable the isolated factory verification worker or configure a remote web build service."
        return [check("Web sandbox", "unavailable", detail)], {"platform": "web", "status": "unavailable", "detail": detail}
    runner = runner or DockerRunner(docker_host=settings.sandbox_docker_host)
    limits = SandboxLimits(timeout_seconds=35)
    started = time.monotonic()
    result = await runner.run("python", files, ["python", "-m", "unittest", "discover", "-s", "tests", "-t", "."],
                              limits, check_mode="review", discard_changes=True)
    checks = []
    if result.error_code or not result.checks:
        status, detail = _run_failure(result.error_code)
        checks.append(check("Unit and integration tests", status, detail))
    else:
        tests = result.checks["tests"]
        success = (tests["status"] == "pass" and tests["total"] > 0 and tests["passed"] == tests["total"] and
                   not any(tests[k] for k in ("errors", "failed", "skipped", "expected_failures",
                                               "unexpected_successes", "cancelled", "todo")))
        checks.append(check("Unit and integration tests", "passed" if success else "failed",
                            "Measured by the sandbox unittest runner.", counts=tests, seconds=result.duration_seconds))
        lint = result.checks["lint"]
        checks.append(check("Static analysis", "passed" if lint["status"] == "pass" else "failed",
                            "Pinned Ruff correctness rules.", files=lint["checked_files"]))
    if result.exit_code or any(item["status"] != "passed" for item in checks):
        status = "unavailable" if checks[0]["status"] == "unavailable" else "failed"
        checks.append(check("HTTP startup", "skipped", "A prerequisite did not pass."))
        return checks, {"platform": "web", "status": status, "detail": "The integrated application was not verified."}

    probe = "medha_factory_smoke.py"
    smoke_files = {**files, probe: Path(__file__).with_name("web_probe.py").read_text(encoding="utf-8")}
    measured = await runner.run("python", smoke_files, ["python", probe], limits, discard_changes=True)
    if measured.error_code:
        status, detail = _run_failure(measured.error_code)
        checks.append(check("Security and HTTP startup", status, detail))
    else:
        secure = measured.exit_code in (0, 42)
        checks.append(check("Security scan", "passed" if secure else "failed",
                            "Pinned Ruff checks for unsafe evaluation, shell, TLS, deserialization, SQL and templating."))
        record = None
        if measured.exit_code == 0:
            try:
                sample = json.loads(measured.stdout)
                if (isinstance(sample, dict) and sample.get("observed_http") == 200 and
                        type(sample.get("startup_ms")) is int and 0 <= sample["startup_ms"] <= 10_000):
                    record = sample
            except (ValueError, RecursionError):
                pass
        checks.append(check("HTTP startup", "passed" if record else "failed" if secure else "skipped",
                            "Started server.py and observed HTML with a title at GET /." if record else
                            "The expected HTTP startup measurement was unavailable.", **(record or {})))
    if any(item["status"] != "passed" for item in checks):
        return checks, {"platform": "web", "status": "failed", "detail": "Verification was incomplete."}
    digest = source_digest(package)
    return checks, {"platform": "web", "status": "passed", "provider": "local", "filename": "web-source.zip",
                    "sha256": digest, "source_sha256": digest, "size_bytes": len(package),
                    "duration_seconds": round(time.monotonic() - started, 3),
                    "detail": "Verified runnable distribution. Extract and run python server.py."}


async def verify(payload: dict, *, runner: SandboxRunner | None = None) -> dict:
    files, platforms = payload.get("files"), payload.get("platforms")
    if (not isinstance(platforms, list) or not platforms or len(platforms) > len(PLATFORMS) or
            any(not isinstance(p, str) or p not in PLATFORMS for p in platforms) or len(set(platforms)) != len(platforms)):
        return {"passed": False, "checks": [check("Build targets", "failed", "Invalid or missing build targets.")], "builds": []}
    try:
        package = source_zip(files)
    except (ValueError, TypeError, UnicodeError):
        return {"passed": False, "checks": [check("Source package", "failed", "Unsafe, oversized or empty source tree.")], "builds": []}

    async def target(platform: str):
        try:
            endpoint = Endpoint.for_platform(platform)
            if endpoint is None and platform == "web":
                return await _verify_web(files, package, runner)
            if endpoint is None:
                detail = f"No {platform} build service is configured."
                return [check(platform + " worker", "unavailable", detail)], {"platform": platform, "status": "unavailable", "detail": detail}
            project_id, user_id = payload.get("project_id"), payload.get("user_id")
            if not isinstance(project_id, str) or not project_id or not isinstance(user_id, str) or not user_id:
                raise BuildError("The build request has no authorized owner or project.")
            async with asyncio.timeout(115):
                build = await remote_build(endpoint, platform, package, project_id, user_id)
            evidence = build.get("checks", [check("Build", build["status"], build.get("detail", ""))])
            return [{**item, "name": platform + " " + item["name"]} for item in evidence], build
        except (BuildError, httpx.HTTPError, TimeoutError) as exc:
            detail = str(exc) if isinstance(exc, BuildError) else "The configured build service was unavailable or timed out."
            return [check(platform + " build", "failed", detail)], {"platform": platform, "status": "failed", "detail": detail}

    results = await asyncio.gather(*(target(platform) for platform in platforms))
    checks = [check("Source package", "passed", "Created a bounded, deterministic ZIP of the integrated files."),
              *(item for items, _ in results for item in items)]
    builds = [build for _, build in results]
    return {"passed": all(build["status"] == "passed" for build in builds), "checks": checks,
            "builds": builds, "source_sha256": source_digest(package)}
