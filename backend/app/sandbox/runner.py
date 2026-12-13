"""Restricted Docker CLI boundary, used only by the separate sandbox worker."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from app.gateway.security import redact
from app.sandbox.checks import PROTOCOL_MAX_BYTES, decode_checks
from app.sandbox.workspace import Workspace, WorkspaceError, ignored_path, safe_relative_path, validate_files


PYTHON_IMAGE = "medha-sandbox-python:3.11.18-v2"
NODE_IMAGE = "medha-sandbox-node:24.22.3-v2"
NODE_WEB_IMAGE = "medha-sandbox-node-web:24.22.3-v1"


def node_web_image_id() -> str | None:
    """Only the operator can supply a content-addressed build image."""
    value = os.getenv("MEDHA_NODE_WEB_IMAGE_ID", "")
    return value if re.fullmatch(r"sha256:[a-f0-9]{64}", value) else None


@dataclass(frozen=True, slots=True)
class SandboxLimits:
    timeout_seconds: float = 30
    memory_mb: int = 256
    cpus: float = 1.0
    pids: int = 32
    max_output_bytes: int = 65_536
    workspace_bytes: int = 8 * 1024 * 1024
    max_files: int = 128
    max_file_bytes: int = 1024 * 1024

    def __post_init__(self):
        numeric = {"timeout_seconds": (0.1, 600), "cpus": (0.1, 2)}
        integer = {"memory_mb": (64, 1024), "pids": (8, 128),
                   "max_output_bytes": (1024, 1024 * 1024),
                   "workspace_bytes": (1024, 32 * 1024 * 1024),
                   "max_files": (1, 512), "max_file_bytes": (1, 8 * 1024 * 1024)}
        for name, (lower, upper) in numeric.items():
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not lower <= value <= upper:
                raise ValueError("invalid_sandbox_limits")
        for name, (lower, upper) in integer.items():
            value = getattr(self, name)
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError("invalid_sandbox_limits")
        if self.max_file_bytes > self.workspace_bytes or self.workspace_bytes > self.memory_mb * 1024 * 1024 // 2:
            raise ValueError("invalid_sandbox_limits")


@dataclass(frozen=True, slots=True)
class SandboxResult:
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    changed_files: dict[str, str] = field(default_factory=dict)
    deleted_files: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    resource_use: dict = field(default_factory=dict)
    error_code: str | None = None
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    checks: dict | None = None


class SandboxRunner(Protocol):
    async def run(self, language: str, files: dict[str, str], command: list[str], limits: SandboxLimits,
                  *, workspace: Path | None = None, job_id: str | None = None,
                  cancel_event: asyncio.Event | None = None, check_mode: str | None = None,
                  discard_changes: bool = False, image_id: str | None = None) -> SandboxResult: ...

    async def cancel(self, job_id: str) -> None: ...


def container_name(job_id: str) -> str:
    if not isinstance(job_id, str) or not job_id or len(job_id) > 128:
        raise ValueError("invalid_sandbox_job")
    return "medha-sandbox-" + hashlib.sha256(job_id.encode("utf-8")).hexdigest()[:40]


def validate_command(language: str, command: list[str]) -> list[str]:
    """Public argv only: command text never reaches a shell on the worker host."""
    if not isinstance(command, list) or not command or len(command) > 20 or any(not isinstance(item, str) or not item or len(item) > 1024 for item in command):
        raise ValueError("invalid_command")
    result = list(command)
    try:
        if language == "python" and result[0] == "python":
            if len(result) == 2 and result[1].endswith(".py"):
                safe_relative_path(result[1])
                return result
            if result[:4] == ["python", "-m", "unittest", "discover"]:
                index = 4
                seen: set[str] = set()
                while index < len(result):
                    option = result[index]
                    if option in seen:
                        raise ValueError("invalid_command")
                    seen.add(option)
                    if option in {"-v", "-q"}:
                        index += 1
                    elif option in {"-s", "-t", "-p"} and index + 1 < len(result):
                        value = result[index + 1]
                        if option == "-p":
                            if not re.fullmatch(r"[A-Za-z0-9_.*? -]{1,100}", value):
                                raise ValueError("invalid_command")
                        elif value != ".":
                            safe_relative_path(value)
                        index += 2
                    else:
                        raise ValueError("invalid_command")
                return result
        elif language in {"node", "javascript"} and result[0] == "node":
            paths = result[2:] if len(result) >= 2 and result[1] == "--test" else result[1:] if len(result) == 2 else None
            if paths is not None and (len(result) >= 2):
                for path in paths:
                    safe_relative_path(path)
                    if not path.endswith((".js", ".mjs", ".cjs")):
                        raise ValueError("invalid_command")
                return result
    except WorkspaceError:
        pass
    raise ValueError("invalid_command")


def _runtime(language: str) -> tuple[str, list[str]]:
    if language == "python":
        return PYTHON_IMAGE, ["/usr/local/bin/python", "-I", "-S", "-B", "/opt/medha/transfer.py"]
    if language == "node_web":
        image = node_web_image_id()
        if not image:
            raise ValueError("node_web_image_unavailable")
        return image, ["/usr/local/bin/node", "--jitless", "--v8-pool-size=1", "/opt/medha/transfer.cjs"]
    if language in {"node", "javascript"}:
        return NODE_IMAGE, ["/usr/local/bin/node", "--jitless", "--v8-pool-size=1", "/opt/medha/transfer.cjs"]
    raise ValueError("invalid_command")


def validate_check_mode(language: str, command: list[str], check_mode: str | None) -> None:
    if check_mode is None:
        return
    if (not isinstance(check_mode, str) or check_mode not in {"tests", "review"}
            or language not in {"python", "node"}
            or language == "python" and command[:4] != ["python", "-m", "unittest", "discover"]
            or language == "node" and command[:2] != ["node", "--test"]):
        raise ValueError("invalid_check_mode")
    validate_command(language, command)


def _check_command(language, command, mode, files, limits):
    arguments = [mode, json.dumps(command, separators=(",", ":")), json.dumps(sorted(files), separators=(",", ":"))]
    if language == "python":
        return ["/usr/local/bin/python", "-I", "-S", "-B", "/opt/medha/checks.py", *arguments]
    return ["/usr/local/bin/node", "--jitless", "--v8-pool-size=1",
            f"--max-old-space-size={max(16, limits.memory_mb // 2)}", "/opt/medha/checks.cjs", *arguments]


def _container_command(language: str, command: list[str], limits: SandboxLimits) -> list[str]:
    if language == "node_web":
        return ["/usr/local/bin/node", "--v8-pool-size=1", "--max-old-space-size=256",
                "/opt/medha/node_web.cjs", command[0]]
    if language == "python":
        prefix = ["/usr/local/bin/python", "-I", "-S", "-B"]
        if command[1] != "-m":
            return [*prefix, "/opt/medha/launch.py", command[1]]
        options: dict[str, str] = {"-s": ".", "-t": ".", "-p": "test*.py"}
        verbose: list[str] = []
        index = 4
        while index < len(command):
            if command[index] in {"-v", "-q"}:
                verbose.append(command[index])
                index += 1
            else:
                options[command[index]] = command[index + 1]
                index += 2
        for key in ("-s", "-t"):
            options[key] = "/workspace" if options[key] == "." else "/workspace/" + options[key]
        return [*prefix, "-m", "unittest", "discover", *[value for item in options.items() for value in item], *verbose]
    prefix = ["/usr/local/bin/node", "--jitless", "--v8-pool-size=1", f"--max-old-space-size={max(16, limits.memory_mb // 2)}"]
    if command[1] == "--test":
        return [*prefix, "--test", *["/workspace/" + path for path in command[2:]]]
    return [*prefix, "/workspace/" + command[1]]


@dataclass(slots=True)
class _ProcessResult:
    code: int
    stdout: bytes = b""
    stderr: bytes = b""
    error: str | None = None
    stdout_truncated: bool = False
    stderr_truncated: bool = False


async def _bounded_process(argv: list[str], *, environment: dict[str, str], timeout: float,
                           max_bytes: int, payload: bytes | None = None,
                           cancel_event: asyncio.Event | None = None,
                           stdout_max_bytes: int | None = None) -> _ProcessResult:
    """Drain both pipes concurrently and kill the client immediately on overflow.

    A Docker client dying does not stop its container. DockerRunner's outer
    finally block independently removes that container on every exit path.
    """
    if cancel_event is not None and cancel_event.is_set():
        return _ProcessResult(130, error="cancelled")
    try:
        process = await asyncio.create_subprocess_exec(*argv, env=environment,
            stdin=asyncio.subprocess.PIPE if payload is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, limit=8192)
    except OSError:
        return _ProcessResult(125, error="sandbox_unavailable")
    overflow = asyncio.Event()
    buffers = [bytearray(), bytearray()]
    truncated = [False, False]

    async def drain(stream: asyncio.StreamReader, index: int):
        while True:
            chunk = await stream.read(4096)
            if not chunk:
                return
            bound = stdout_max_bytes if index == 0 and stdout_max_bytes is not None else max_bytes
            remaining = bound - len(buffers[index])
            buffers[index].extend(chunk[:remaining])
            if len(chunk) > remaining:
                truncated[index] = True
                overflow.set()
                # Keep draining discarded bytes until the killed client closes
                # its pipe; abandoning a full StreamReader leaks its transport.

    async def feed():
        if process.stdin is None:
            return
        try:
            process.stdin.write(payload or b"")
            await process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            process.stdin.close()

    assert process.stdout is not None and process.stderr is not None
    readers = [asyncio.create_task(drain(process.stdout, 0)), asyncio.create_task(drain(process.stderr, 1))]
    writer = asyncio.create_task(feed())
    waiter = asyncio.create_task(process.wait())
    overflow_waiter = asyncio.create_task(overflow.wait())
    cancel_waiter = asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
    watchers = {waiter, overflow_waiter} | ({cancel_waiter} if cancel_waiter is not None else set())
    error = None
    code = 125
    try:
        completed, _ = await asyncio.wait(watchers, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        if cancel_event is not None and cancel_event.is_set():
            error, code = "cancelled", 130
        elif overflow.is_set():
            error, code = "output_limit", 126
        elif waiter not in completed:
            error, code = "timeout", 124
        else:
            code = waiter.result()
        if error is not None and process.returncode is None:
            process.kill()
        try:
            await asyncio.wait_for(asyncio.shield(waiter), 2)
            await asyncio.wait_for(asyncio.gather(*readers), 1)
        except asyncio.TimeoutError:
            error, code = error or "timeout", code if error else 124
        if overflow.is_set() and error is None:
            error, code = "output_limit", 126
        return _ProcessResult(code, bytes(buffers[0]), bytes(buffers[1]), error, *truncated)
    finally:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        try:
            await asyncio.wait_for(process.wait(), 2)
        except asyncio.TimeoutError:
            pass
        try:
            await asyncio.wait_for(asyncio.gather(*readers, writer, return_exceptions=True), 1)
        except asyncio.TimeoutError:
            # A pathological child retaining a pipe after its parent died must
            # not keep a host descriptor alive. asyncio's Process has no public
            # close method; close its CPython transport in this exceptional path.
            process._transport.close()
        for task in [*watchers, *readers, writer]:
            if not task.done():
                task.cancel()
        await asyncio.gather(*watchers, *readers, writer, return_exceptions=True)


class DockerRunner:
    def __init__(self, docker_binary: str | None = None, docker_host: str = "unix:///var/run/docker.sock"):
        if not re.fullmatch(r"unix:///[-A-Za-z0-9_./]+", docker_host) or ".." in docker_host[7:].split("/"):
            raise ValueError("invalid_docker_endpoint")
        self.docker = docker_binary or shutil.which("docker")
        self.docker_host = docker_host

    def _environment(self, configuration: str) -> dict[str, str]:
        # Never inherit provider keys, proxy credentials, or Docker auth/plugins.
        return {"PATH": os.defpath, "LANG": "C.UTF-8", "DOCKER_HOST": self.docker_host,
                "DOCKER_CONFIG": configuration}

    async def _call(self, args: list[str], environment: dict[str, str], *, timeout: float = 4,
                    max_bytes: int = 8192, payload: bytes | None = None,
                    cancel_event: asyncio.Event | None = None, stdout_max_bytes: int | None = None) -> _ProcessResult:
        if not self.docker:
            return _ProcessResult(125, error="sandbox_unavailable")
        return await _bounded_process([self.docker, *args], environment=environment, timeout=timeout,
            max_bytes=max_bytes, payload=payload, cancel_event=cancel_event, stdout_max_bytes=stdout_max_bytes)

    async def _resolve(self, language: str, environment: dict[str, str], cancel_event: asyncio.Event | None = None,
                       image_id: str | None = None) -> str | None:
        image, _ = _runtime(language)
        if language == "node_web":
            if image_id is not None and image_id != image:
                return None
            image_id = image
        if image_id is not None:
            if not re.fullmatch(r"sha256:[a-f0-9]{64}", image_id):
                return None
            image = image_id
        # Host support must be proven; rootless setups may silently ignore flags.
        info = await self._call(["info", "--format", '{{json .}}'], environment, max_bytes=262144, cancel_event=cancel_event)
        if info.code != 0 or info.error:
            return None
        try:
            facts = json.loads(info.stdout)
            required = ("MemoryLimit", "SwapLimit", "CpuCfsPeriod", "CpuCfsQuota", "PidsLimit")
            if facts.get("OSType") != "linux" or any(facts.get(key) is not True for key in required):
                return None
        except (ValueError, AttributeError, TypeError):
            return None
        present = await self._call(["image", "inspect", "--format", "{{.Id}}", image], environment, cancel_event=cancel_event)
        if present.code or present.error or not re.fullmatch(rb"sha256:[a-f0-9]{64}\s*", present.stdout):
            return None
        resolved = present.stdout.strip().decode("ascii")
        return resolved if image_id is None or resolved == image_id else None

    async def available(self, language: str = "python", *, image_id: str | None = None) -> bool:
        if not self.docker:
            return False
        try:
            with tempfile.TemporaryDirectory(prefix="medha-docker-config-") as configuration:
                return bool(await self._resolve(language, self._environment(configuration), image_id=image_id))
        except ValueError:
            return False

    async def _remove(self, name: str, environment: dict[str, str]) -> bool:
        removal = await self._call(["rm", "--force", name], environment, timeout=3)
        return removal.code == 0 or (removal.code == 1 and not removal.error and
            (b"No such container" in removal.stderr or b"No such object" in removal.stderr))

    async def cancel(self, job_id: str) -> None:
        with tempfile.TemporaryDirectory(prefix="medha-docker-config-") as configuration:
            if not await self._remove(container_name(job_id), self._environment(configuration)):
                raise RuntimeError("sandbox_cleanup_failed")

    def _launch_args(self, name: str, image: str, helper: list[str], limits: SandboxLimits,
                     *, browser: bool = False) -> list[str]:
        # The browser needs scratch space for an ephemeral profile. It may
        # neither write to the image nor see a host browser or its cookies.
        # Renderer buffers can exceed the single-source-file cap. Only the
        # observation container needs larger scratch files. Transfer still
        # enforces max_file_bytes and no runtime writes leave that container.
        file_limit = 16 * 1024 * 1024 if browser else limits.max_file_bytes
        temporary = ["--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=100663296,nr_inodes=4096,mode=0700,uid=65534,gid=65534"]
        return ["run", "--detach", "--name", name, "--pull=never", "--network=none", "--ipc=none", "--read-only",
            "--user=65534:65534", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            f"--pids-limit={limits.pids}", f"--memory={limits.memory_mb}m", f"--memory-swap={limits.memory_mb}m",
            f"--cpus={limits.cpus}", "--ulimit", f"cpu={math.ceil(limits.timeout_seconds) + 2}:{math.ceil(limits.timeout_seconds) + 2}",
            "--ulimit", "core=0:0", "--ulimit", "nofile=512:512" if browser else "nofile=128:128", "--ulimit", f"fsize={file_limit}:{file_limit}",
            "--log-driver=none", "--restart=no", "--workdir=/workspace", "--hostname=medha-sandbox",
            "--env=PYTHONDONTWRITEBYTECODE=1", "--env=PYTHONHASHSEED=0", "--env=UV_THREADPOOL_SIZE=1",
            "--env=TMPDIR=/workspace", "--env=NODE_ENV=test",
            "--tmpfs", f"/workspace:rw,noexec,nosuid,nodev,size={limits.workspace_bytes},nr_inodes={limits.max_files * 18 + 64},mode=0700,uid=65534,gid=65534",
            *(temporary if browser else []),
            # PID1 exits independently if its host worker dies. Starting the
            # container before transfer/execution needs this small fixed margin.
            "--entrypoint", helper[0], image, *helper[1:], "idle", str(math.ceil(limits.timeout_seconds) + 15)]

    async def _sample_resources(self, name: str, environment: dict[str, str], values: dict,
                                stop: asyncio.Event):
        while not stop.is_set() and values["samples"] < 32:
            sample = await self._call(["stats", "--no-stream", "--format", "{{json .}}", name], environment, timeout=2)
            if sample.code == 0 and not sample.error:
                try:
                    data = json.loads(sample.stdout)
                    text = str(data.get("MemUsage", "")).split("/")[0].strip()
                    match = re.fullmatch(r"([0-9.]+)\s*(B|KiB|MiB|GiB|kB|MB|GB)", text)
                    if match:
                        multipliers = {"B": 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3,
                                       "kB": 1000, "MB": 1000**2, "GB": 1000**3}
                        measured = int(float(match[1]) * multipliers[match[2]])
                        values["peak_memory_bytes"] = max(values["peak_memory_bytes"] or 0, measured)
                    pids = int(data.get("PIDs", ""))
                    values["peak_pids"] = max(values["peak_pids"] or 0, pids)
                    values["samples"] += 1
                    values["measurement"] = "sampled_docker_stats_not_exact_peaks"
                except (ValueError, TypeError, AttributeError, OverflowError):
                    pass
            try:
                await asyncio.wait_for(stop.wait(), 1)
            except asyncio.TimeoutError:
                pass

    async def run(self, language: str, files: dict[str, str], command: list[str], limits: SandboxLimits,
                  *, workspace: Path | None = None, job_id: str | None = None,
                  cancel_event: asyncio.Event | None = None, check_mode: str | None = None,
                  discard_changes: bool = False, image_id: str | None = None) -> SandboxResult:
        started = time.monotonic()
        initial: dict[str, str]
        try:
            if not isinstance(limits, SandboxLimits):
                raise ValueError("invalid_sandbox_limits")
            if language == "node_web":
                # Factory verification only. The public agent command validator
                # deliberately does not expose this profile or its tooling.
                if (command not in (["tests"], ["browser"]) or workspace is not None
                        or check_mode is not None or not discard_changes):
                    raise ValueError("invalid_command")
                if not node_web_image_id():
                    return SandboxResult(125, error_code="sandbox_unavailable")
                argv = list(command)
            else:
                argv = validate_command(language, command)
            validate_check_mode(language, argv, check_mode)
            _, helper = _runtime(language)
            initial = Workspace(workspace, limits, create=False).snapshot() if workspace is not None else {}
            initial.update(validate_files(files, limits))
            initial = validate_files(initial, limits)
            name = container_name(job_id or uuid.uuid4().hex)
            # Known secrets are refused, never transferred to the candidate.
            if any(redact(path) != path or redact(content) != content for path, content in initial.items()):
                raise ValueError("sensitive_input")
        except WorkspaceError as issue:
            return SandboxResult(125, error_code=issue.code)
        except (ValueError, TypeError):
            return SandboxResult(125, error_code="invalid_request")
        if cancel_event is not None and cancel_event.is_set():
            return SandboxResult(130, error_code="cancelled")
        if not self.docker:
            return SandboxResult(125, error_code="sandbox_unavailable")
        resources = {"measurement": "unavailable", "peak_memory_bytes": None, "peak_pids": None,
                     "samples": 0, "oom_killed": None, "memory_limit_bytes": limits.memory_mb * 1024 * 1024,
                     "cpu_limit": limits.cpus, "pids_limit": limits.pids, "workspace_limit_bytes": limits.workspace_bytes}
        output = _ProcessResult(125, error="sandbox_unavailable")
        changed: dict[str, str] = {}
        deleted: list[str] = []
        checks = None
        launched = False
        cleanup_ok = True
        sampler: asyncio.Task | None = None
        stop_sampler = asyncio.Event()
        with tempfile.TemporaryDirectory(prefix="medha-docker-config-") as configuration:
            environment = self._environment(configuration)
            try:
                # Launch the inspected immutable image, even if a tag changes during preflight.
                image = await self._resolve(language, environment, cancel_event, image_id)
                if not image:
                    cancelled = cancel_event is not None and cancel_event.is_set()
                    return SandboxResult(130 if cancelled else 125, error_code="cancelled" if cancelled else "sandbox_unavailable", duration_seconds=time.monotonic() - started, resource_use=resources)
                resources["image_id"] = image
                launched = True  # Cleanup even if the client loses the start reply.
                args = self._launch_args(name, image, helper, limits, browser=language == "node_web" and argv == ["browser"])
                launch = await self._call(args, environment, cancel_event=cancel_event)
                if launch.code != 0 or launch.error:
                    output = _ProcessResult(launch.code or 125, error=launch.error or "sandbox_unavailable")
                else:
                    payload = {"files": {path: base64.b64encode(content.encode()).decode("ascii") for path, content in initial.items()},
                               "limits": {"bytes": limits.workspace_bytes, "files": limits.max_files, "file_bytes": limits.max_file_bytes}}
                    load = await self._call(["exec", "--interactive", name, *helper, "write"], environment,
                        payload=json.dumps(payload, separators=(",", ":")).encode(), cancel_event=cancel_event)
                    if load.code != 0 or load.error:
                        output = _ProcessResult(load.code or 125, error=load.error or "sandbox_protocol_error")
                    else:
                        sampler = asyncio.create_task(self._sample_resources(name, environment, resources, stop_sampler))
                        command_args = (_check_command(language, argv, check_mode, initial, limits) if check_mode
                                        else _container_command(language, argv, limits))
                        call_limits = {"stdout_max_bytes": PROTOCOL_MAX_BYTES} if check_mode else {}
                        output = await self._call(["exec", "--workdir=/workspace", name, *command_args],
                            environment, timeout=limits.timeout_seconds, max_bytes=limits.max_output_bytes,
                            cancel_event=cancel_event, **call_limits)
                        if check_mode and not output.error:
                            try:
                                checks = decode_checks(output.stdout, language, check_mode)
                                failed = checks["tests"]["status"] == "fail" or checks["lint"]["status"] == "fail"
                                if output.code != (1 if failed else 0):
                                    raise ValueError("sandbox_check_protocol_error")
                                # Protocol data has its own typed field; ordinary candidate
                                # output is only the separately bounded diagnostic stream.
                                output.stdout = b""
                            except ValueError:
                                checks = None
                                output.error = "sandbox_check_protocol_error"
                                output.code = output.code or 125
                        stop_sampler.set()
                        if sampler:
                            sampler.cancel()
                            await asyncio.gather(sampler, return_exceptions=True)
                            sampler = None
                        # An integration check is disposable. Its runtime files (for
                        # example SQLite databases) must never be imported as source.
                        if not output.error and not discard_changes:
                            collect = await self._call(["exec", name, *helper, "read", str(limits.workspace_bytes),
                                str(limits.max_files), str(limits.max_file_bytes)], environment,
                                max_bytes=limits.workspace_bytes * 2 + limits.max_files * 2048 + 8192, cancel_event=cancel_event)
                            try:
                                if collect.code != 0 or collect.error:
                                    raise ValueError()
                                returned = json.loads(collect.stdout)
                                if not isinstance(returned, dict) or set(returned) != {"files"} or not isinstance(returned["files"], dict):
                                    raise ValueError()
                                if len(returned["files"]) > limits.max_files:
                                    raise WorkspaceError("workspace_quota")
                                snapshot = {}
                                for path, encoded in returned["files"].items():
                                    safe_relative_path(path)
                                    if not isinstance(encoded, str) or len(encoded) > limits.max_file_bytes * 2 + 8:
                                        raise ValueError()
                                    snapshot[path] = base64.b64decode(encoded, validate=True).decode("utf-8", errors="strict")
                                snapshot = validate_files(snapshot, limits)
                                if any(redact(path) != path or redact(content) != content for path, content in snapshot.items()):
                                    raise ValueError()
                                snapshot = {path: content for path, content in snapshot.items() if not ignored_path(path)}
                                changed = {path: content for path, content in snapshot.items() if initial.get(path) != content}
                                deleted = sorted(set(initial) - set(snapshot))
                            except (ValueError, TypeError, UnicodeError, WorkspaceError):
                                output.error = collect.error or "sandbox_protocol_error"
                                if output.code == 0:
                                    output.code = collect.code or 125
                # State belongs to Docker, not candidate-generated stdout.
                if launched and not (cancel_event and cancel_event.is_set()):
                    state = await self._call(["inspect", "--format", "{{json .State}}", name], environment)
                    if state.code == 0 and not state.error:
                        try:
                            oom = json.loads(state.stdout).get("OOMKilled")
                            resources["oom_killed"] = oom if type(oom) is bool else None
                        except (ValueError, AttributeError):
                            pass
            finally:
                stop_sampler.set()
                if sampler:
                    sampler.cancel()
                    await asyncio.gather(sampler, return_exceptions=True)
                if launched:
                    cleanup_ok = await asyncio.shield(self._remove(name, environment))
        if not cleanup_ok:
            output.error = "sandbox_cleanup_failed"
            output.code = output.code or 125
            changed, deleted = {}, []
        if output.error:
            checks = None
        sanitized_stdout = redact(output.stdout.decode("utf-8", errors="replace")).encode("utf-8")
        sanitized_stderr = redact(output.stderr.decode("utf-8", errors="replace")).encode("utf-8")
        return SandboxResult(output.code, sanitized_stdout[:limits.max_output_bytes].decode("utf-8", errors="ignore"),
            sanitized_stderr[:limits.max_output_bytes].decode("utf-8", errors="ignore"), changed, deleted, time.monotonic() - started,
            resources, output.error, output.stdout_truncated or len(sanitized_stdout) > limits.max_output_bytes,
            output.stderr_truncated or len(sanitized_stderr) > limits.max_output_bytes, checks)
