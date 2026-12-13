"""Verify an immutable integrated source snapshot on isolated build workers."""
from __future__ import annotations

import asyncio
import time
import tomllib
from pathlib import Path

import httpx

from app.core.config import settings
from app.factory.builds import BuildError, Endpoint, PLATFORMS, remote_build, source_digest, source_zip
from app.factory import node_contract, repair
from app.factory.profiles import registry
from app.factory.profiles.execution import WebJob, check
from app.sandbox.runner import DockerRunner, SandboxRunner


def _portable_project(files: dict[str, str], full: bool = False) -> str | None:
    if "server.py" not in files:
        return "The portable web runner requires server.py as its entry point."
    if "tests/__init__.py" not in files or not any(
            path.startswith("tests/") and Path(path).match("test_*.py") for path in files):
        return "Add tests/__init__.py and functional unittest cases in tests/test_*.py."
    if full:
        return None  # The strict profile resolver checks the Python declarations and lock.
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


async def _verify_web(files: dict[str, str], package: bytes, runner: SandboxRunner | None, payload: dict):
    full = payload.get("web_runtime") == "typescript" or registry.uses_client(files)
    issue = _portable_project(files, full)
    resolved = registry.Resolution(False)
    if full:
        try:
            resolved = registry.validate(files)
        except BuildError as error:
            issue = str(error)
    if issue:
        return [check("Web project contract", "failed", issue, error={"category": "dependency"})], {
            "platform": "web", "status": "failed", "detail": issue}
    if runner is None and not settings.sandbox_enabled:
        detail = "Enable the isolated factory verification worker with the required runtime images."
        return [check("Web sandbox", "unavailable", detail)], {"platform": "web", "status": "unavailable", "detail": detail}
    runner = runner or DockerRunner(docker_host=settings.sandbox_docker_host)
    job = WebJob(runner, files, full, payload.get("progress"), registry.PDF if resolved.pdf else registry.PYTHON)
    started = time.monotonic()
    if full:
        job.checks.append(check("Dependency policy", "passed", "Reviewed manifests and offline compiler lock.",
                                dependencies=resolved.provenance()))
    if not await job.execute():
        status = "unavailable" if any(row["status"] == "unavailable" for row in job.checks) else "failed"
        return job.checks, {"platform": "web", "status": status, "detail": "The application was not verified."}
    dist = source_zip({**files, **job.outputs}) if full else package
    digest = source_digest(dist)
    build = {"platform": "web", "status": "passed", "provider": "local", "filename": "web-source.zip",
             "sha256": digest, "source_sha256": source_digest(package), "size_bytes": len(dist),
             "duration_seconds": round(time.monotonic() - started, 3),
             "detail": "Verified runnable distribution. Extract and run python server.py."}
    if resolved.pdf:
        build["detail"] = "Verified PDF distribution. Use the reviewed PDF image or install requirements.lock with hash checking."
    if full:
        revision = payload.get("revision", 1)
        build.update(provider="profiles", filename=f"web-r{revision}-{digest[:16]}.zip", revision=revision,
                     images=job.pins, outputs=job.outputs, asset_sha256=source_digest(job.outputs["client.js"].encode()))
    return job.checks, build


async def verify(payload: dict, *, runner: SandboxRunner | None = None) -> dict:
    files, platforms = payload.get("files"), payload.get("platforms")
    if (not isinstance(platforms, list) or not platforms or len(platforms) > len(PLATFORMS) or
            any(not isinstance(p, str) or p not in PLATFORMS for p in platforms) or len(set(platforms)) != len(platforms)):
        return {"passed": False, "checks": [check("Build targets", "failed", "Invalid or missing build targets.")], "builds": []}
    try:
        package = source_zip(files)
    except (ValueError, TypeError, UnicodeError):
        return {"passed": False, "checks": [check("Source package", "failed", "Unsafe, oversized or empty source tree.")], "builds": []}

    baseline = payload.get("repair_guard") or {}
    sha256 = source_digest(package)
    issue = repair.violation(baseline, files, sha256)
    if issue:
        return {"passed": False, "source_sha256": sha256,
                "checks": [check("Regression protection", "failed", issue, error={"category": "regression"})],
                "builds": [{"platform": p, "status": "failed", "detail": issue} for p in platforms]}

    server = payload.get("web_runtime") == "node_server"
    if server:
        try:
            if "web" not in platforms:
                raise BuildError("A Node server requires the web target.")
            manifest = node_contract.build_manifest(files, sha256)
        except BuildError as error:
            # Validate before launching *any* platform's worker for this snapshot.
            return {"passed": False, "source_sha256": sha256,
                    "checks": [check("Dependency policy", "failed", str(error), error={"category": "dependency"})],
                    "builds": [{"platform": p, "status": "failed", "detail": str(error)} for p in platforms]}

    async def target(platform: str):
        try:
            if platform == "web" and server:
                from app.factory.node_build import verify_node
                checked, artifact = await verify_node(files, package, runner, progress=payload.get("progress"))
                if artifact["status"] == "passed":
                    revision = payload.get("revision", 1)
                    artifact.update(revision=revision, filename=f"web-r{revision}-{sha256[:16]}.zip")
                policy = check("Dependency policy", "passed", "Verified compiler, types and package lock.",
                               dependencies=manifest["dependencies"])
                return [policy, *checked], artifact
            # An older remote web receipt cannot attest the compiled-client policy.
            if platform == "web" and (payload.get("web_runtime") == "typescript" or registry.uses_client(files)):
                return await _verify_web(files, package, runner, payload)
            endpoint = Endpoint.for_platform(platform)
            if endpoint is None and platform == "web":
                return await _verify_web(files, package, runner, payload)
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
    if baseline:
        checks.insert(1, check("Regression protection", "passed", "Original tests preserved and source changed.",
                               tests_sha256=baseline["tests_sha256"], failed_sha256=baseline["failed_sha256"]))
    builds = [build for _, build in results]
    return {**({"manifest": manifest} if server else {}),
            "passed": all(build["status"] == "passed" for build in builds), "checks": checks,
            "builds": builds, "source_sha256": source_digest(package)}
