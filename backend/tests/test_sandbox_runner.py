from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from app.sandbox.runner import (DockerRunner, NODE_IMAGE, PYTHON_IMAGE, SandboxLimits,
    SandboxResult, _ProcessResult, _bounded_process, container_name, validate_command)
from app.sandbox.workspace import Workspace


class FakeDocker(DockerRunner):
    """Model the Docker CLI protocol, never launch candidate code on the host."""
    def __init__(self, snapshot=None, execution=None):
        super().__init__(docker_binary="/fake/docker")
        self.calls = []
        self.snapshot = snapshot
        self.execution = execution or _ProcessResult(0, b"done\n")
        self.loaded = {}
        self.facts = {"OSType": "linux", "MemoryLimit": True, "SwapLimit": True,
                      "CpuCfsPeriod": True, "CpuCfsQuota": True, "PidsLimit": True}
        self.fail = None
        self.bad_output = None
        self.entered = None
        self.release = None
        self.block_execution = False

    async def _call(self, args, environment, **kwargs):
        self.calls.append((args, dict(environment), kwargs))
        if args[0] == "info":
            if self.entered:
                self.entered.set()
                await self.release.wait()
            return _ProcessResult(0, json.dumps(self.facts).encode())
        if args[0] == "image":
            return _ProcessResult(1) if self.fail == "image" else _ProcessResult(0, b"sha256:" + b"a" * 64)
        if args[0] == "run":
            return _ProcessResult(125, stderr=b"untrusted daemon detail") if self.fail == "launch" else _ProcessResult(0, b"container-id")
        if args[0] == "stats":
            return _ProcessResult(0, b'{"MemUsage":"24MiB / 256MiB","PIDs":"2"}')
        if args[0] == "inspect":
            return _ProcessResult(0, b'{"OOMKilled":false}')
        if args[0] == "rm":
            return _ProcessResult(125, error="sandbox_unavailable") if self.fail == "remove" else _ProcessResult(0)
        if args[0] == "exec" and args[-1] == "write":
            value = json.loads(kwargs["payload"])
            self.loaded = {name: base64.b64decode(encoded).decode() for name, encoded in value["files"].items()}
            return _ProcessResult(79) if self.fail == "write" else _ProcessResult(0)
        if args[0] == "exec" and "read" in args:
            if self.bad_output is not None:
                return _ProcessResult(0, self.bad_output)
            snapshot = self.loaded if self.snapshot is None else self.snapshot
            value = {"files": {name: base64.b64encode(content.encode()).decode() for name, content in snapshot.items()}}
            return _ProcessResult(79) if self.fail == "read" else _ProcessResult(0, json.dumps(value).encode())
        if args[0] == "exec":
            if self.block_execution:
                await kwargs["cancel_event"].wait()
                return _ProcessResult(130, b"partial", error="cancelled")
            return self.execution
        raise AssertionError("Unexpected trusted Docker command")


def run_fake(runner, **kwargs):
    return asyncio.run(runner.run("python", {"main.py": "print('done')"}, ["python", "main.py"], SandboxLimits(), **kwargs))


def test_sandbox_limits_are_immutable_and_bound_every_resource():
    defaults = SandboxLimits()
    with pytest.raises(FrozenInstanceError):
        defaults.pids = 0
    for values in [{"timeout_seconds": 0}, {"timeout_seconds": float("nan")}, {"cpus": float("inf")},
        {"cpus": True}, {"memory_mb": 4096}, {"pids": 0}, {"pids": 16.0}, {"max_files": 0},
        {"max_file_bytes": 9 * 1024 * 1024}, {"workspace_bytes": 0}, {"max_output_bytes": 2},
        {"workspace_bytes": 1024, "max_file_bytes": 2048}]:
        with pytest.raises(ValueError, match="invalid_sandbox_limits"):
            SandboxLimits(**values)
    assert SandboxResult(0).changed_files == {}


@pytest.mark.parametrize("language,command", [
    ("python", ["sh", "-c", "whoami"]), ("python", ["python", "-c", "print('unsafe')"]),
    ("python", ["python", "-m", "pip", "install", "package"]), ("python", ["python", "/etc/passwd.py"]),
    ("python", ["python", "../outside.py"]), ("python", ["python", "file.py; echo x"]),
    ("python", ["python", "-m", "unittest", "discover", "-s", "../outside"]),
    ("python", ["python", "-m", "unittest", "discover", "-p", "../../*.py"]),
    ("python", ["python", "-m", "unittest", "discover", "--unknown"]),
    ("node", ["npm", "install"]), ("node", ["node", "--eval", "console.log(1)"]),
    ("node", ["node", "--test", "--import", "outside.js"]), ("node", ["node", "-e"]),
    ("ruby", ["ruby", "main.rb"]), ("python", "python main.py"), ("python", []),
])
def test_command_allowlist_rejects_shell_installer_path_and_option_injection(language, command):
    with pytest.raises(ValueError):
        validate_command(language, command)


@pytest.mark.parametrize("language,command", [
    ("python", ["python", "src/main.py"]),
    ("python", ["python", "-m", "unittest", "discover", "-s", "tests", "-t", ".", "-p", "test_*.py", "-v"]),
    ("node", ["node", "main.js"]), ("javascript", ["node", "main.mjs"]),
    ("node", ["node", "--test"]), ("node", ["node", "--test", "tests/add.test.cjs"]),
])
def test_supported_commands_remain_exact_argv_and_are_copied(language, command):
    checked = validate_command(language, command)
    assert checked == command and checked is not command


def test_invalid_requests_and_absent_docker_never_execute_on_the_host(monkeypatch):
    monkeypatch.setattr("app.sandbox.runner.shutil.which", lambda _: None)
    runner = DockerRunner()
    assert run_fake(runner).error_code == "sandbox_unavailable"
    invalid = FakeDocker()
    result = asyncio.run(invalid.run("python", {"../escape.py": "pass"}, ["python", "main.py"], SandboxLimits()))
    assert result.error_code == "workspace_unsafe"
    assert invalid.calls == []
    result = asyncio.run(invalid.run("python", {}, ["bash", "-c", "echo x"], SandboxLimits()))
    assert result.error_code == "invalid_request" and invalid.calls == []


@pytest.mark.parametrize("capability", ["MemoryLimit", "SwapLimit", "CpuCfsPeriod", "CpuCfsQuota", "PidsLimit", "OSType"])
def test_missing_kernel_controls_fail_closed_before_container_launch(capability):
    runner = FakeDocker()
    runner.facts.pop(capability)
    result = run_fake(runner)
    assert result.error_code == "sandbox_unavailable"
    assert all(call[0][0] != "run" for call in runner.calls)


def test_local_image_is_required_and_never_pulled():
    runner = FakeDocker()
    runner.fail = "image"
    result = run_fake(runner)
    assert result.error_code == "sandbox_unavailable"
    assert [call[0][0] for call in runner.calls] == ["info", "image"]


def test_launch_includes_every_isolation_boundary_and_no_host_mounts(monkeypatch):
    monkeypatch.setenv("MEDHA_AUTH_SECRET", "fixture-secret-held-only-in-environment-for-test")
    monkeypatch.setenv("HTTP_PROXY", "http://credential@proxy.invalid")
    runner = FakeDocker()
    result = run_fake(runner, job_id="attempt-1")
    assert result.exit_code == 0 and result.error_code is None
    launch = next(args for args, _, _ in runner.calls if args[0] == "run")
    for flag in ["--pull=never", "--network=none", "--ipc=none", "--read-only", "--user=65534:65534", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", "--pids-limit=32", "--memory=256m", "--memory-swap=256m", "--cpus=1.0",
        "--log-driver=none", "--restart=no", "core=0:0", "nofile=128:128", "--tmpfs"]:
        assert flag in launch
    tmpfs = launch[launch.index("--tmpfs") + 1]
    assert "size=8388608" in tmpfs and "noexec,nosuid,nodev" in tmpfs and "uid=65534,gid=65534" in tmpfs
    assert "--volume" not in launch and "--mount" not in launch and "-v" not in launch
    assert "sha256:" + "a" * 64 in launch and PYTHON_IMAGE not in launch and container_name("attempt-1") in launch
    assert launch[-2:] == ["idle", "45"]
    for _, environment, _ in runner.calls:
        assert set(environment) == {"PATH", "LANG", "DOCKER_HOST", "DOCKER_CONFIG"}
        assert environment["DOCKER_HOST"] == "unix:///var/run/docker.sock"
    assert runner.calls[-1][0] == ["rm", "--force", container_name("attempt-1")]


def test_node_uses_its_pinned_image_and_fixed_runtime_flags():
    runner = FakeDocker()
    result = asyncio.run(runner.run("node", {"main.js": "console.log('done')"}, ["node", "main.js"], SandboxLimits()))
    assert result.exit_code == 0
    launch = next(args for args, _, _ in runner.calls if args[0] == "run")
    assert "sha256:" + "a" * 64 in launch and NODE_IMAGE not in launch
    executed = next(args for args, _, _ in runner.calls if args[0] == "exec" and "--workdir=/workspace" in args)
    assert "--jitless" in executed and "--v8-pool-size=1" in executed and "/workspace/main.js" in executed


def test_runner_returns_changes_without_publishing_persistent_workspace(tmp_path):
    workspace = Workspace(tmp_path / "run")
    workspace.write("NOTES.md", "original")
    workspace.write("remove.txt", "remove later")
    snapshot = {"NOTES.md": "new", "main.py": "print('done')", "created.txt": "artifact"}
    runner = FakeDocker(snapshot)
    result = run_fake(runner, workspace=workspace.root)
    assert result.changed_files == {"NOTES.md": "new", "created.txt": "artifact"}
    assert result.deleted_files == ["remove.txt"]
    assert workspace.snapshot() == {"NOTES.md": "original", "remove.txt": "remove later"}


def test_supplied_snapshot_and_command_cannot_be_mutated_after_execution_starts():
    async def scenario():
        runner = FakeDocker()
        runner.entered, runner.release = asyncio.Event(), asyncio.Event()
        files = {"main.py": "print('original')"}
        command = ["python", "main.py"]
        task = asyncio.create_task(runner.run("python", files, command, SandboxLimits()))
        await runner.entered.wait()
        files["main.py"] = "changed after submission"
        command[:] = ["sh", "-c", "malicious"]
        runner.release.set()
        result = await task
        assert runner.loaded == {"main.py": "print('original')"}
        assert result.exit_code == 0
        assert all("malicious" not in args for args, _, _ in runner.calls)
    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["launch", "write", "read", "remove"])
def test_every_failed_stage_still_removes_the_candidate(failure):
    runner = FakeDocker()
    runner.fail = failure
    result = run_fake(runner, job_id="failed-attempt")
    assert result.exit_code != 0
    assert result.error_code is not None
    assert result.changed_files == {} and result.deleted_files == []
    assert runner.calls[-1][0] == ["rm", "--force", container_name("failed-attempt")]
    assert "untrusted daemon detail" not in result.stderr
    if failure == "remove":
        assert result.error_code == "sandbox_cleanup_failed"


@pytest.mark.parametrize("execution", [
    _ProcessResult(124, b"partial", error="timeout"),
    _ProcessResult(126, b"bounded", error="output_limit", stdout_truncated=True),
    _ProcessResult(130, b"partial", error="cancelled"),
])
def test_timeout_overflow_and_cancellation_preserve_partial_output_then_remove(execution):
    runner = FakeDocker(execution=execution)
    result = run_fake(runner)
    assert result.exit_code == execution.code and result.error_code == execution.error
    assert result.stdout.encode() == execution.stdout
    assert result.stdout_truncated == execution.stdout_truncated
    assert not any(args[0] == "exec" and "read" in args for args, _, _ in runner.calls)
    assert runner.calls[-1][0][0] == "rm"


def test_cancellation_event_interrupts_execution_and_cleanup_is_scoped_to_attempt():
    async def scenario():
        runner = FakeDocker()
        runner.block_execution = True
        cancellation = asyncio.Event()
        task = asyncio.create_task(runner.run("python", {"main.py": "pass"}, ["python", "main.py"],
            SandboxLimits(), job_id="current-attempt", cancel_event=cancellation))
        while not any(args[0] == "exec" and "--workdir=/workspace" in args for args, _, _ in runner.calls):
            await asyncio.sleep(0)
        cancellation.set()
        result = await asyncio.wait_for(task, 1)
        assert result.error_code == "cancelled" and result.exit_code == 130
        assert runner.calls[-1][0] == ["rm", "--force", container_name("current-attempt")]
        await runner.cancel("abandoned-attempt")
        assert runner.calls[-1][0] == ["rm", "--force", container_name("abandoned-attempt")]
    asyncio.run(scenario())


def test_task_cancellation_also_removes_container():
    async def scenario():
        runner = FakeDocker()
        runner.block_execution = True
        task = asyncio.create_task(runner.run("python", {"main.py": "pass"}, ["python", "main.py"],
            SandboxLimits(), job_id="task-cancel", cancel_event=asyncio.Event()))
        while not any(args[0] == "exec" and "--workdir=/workspace" in args for args, _, _ in runner.calls):
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert runner.calls[-1][0] == ["rm", "--force", container_name("task-cancel")]
    asyncio.run(scenario())


@pytest.mark.parametrize("output", [
    b"not json", b'{"files":{"../escape":"eA=="}}', b'{"files":{"link":{"target":"/etc/passwd"}}}',
    b'{"files":{"data":"/w=="}}', b'{"files":{"data":"not base64!"}}',
    b'{"files":{},"host_path":"/outside"}', b'[]',
])
def test_malicious_transfer_output_is_rejected_before_publication(output):
    runner = FakeDocker()
    runner.bad_output = output
    result = run_fake(runner)
    assert result.error_code == "sandbox_protocol_error" and result.exit_code != 0
    assert not result.changed_files and not result.deleted_files


def test_known_keys_never_enter_candidate_files_or_escape_in_output(monkeypatch, caplog):
    secret = "synthetic-environment-only-private-key-value"
    monkeypatch.setenv("MEDHA_AUTH_SECRET", secret)
    runner = FakeDocker()
    result = asyncio.run(runner.run("python", {"main.py": secret}, ["python", "main.py"], SandboxLimits()))
    assert result.error_code == "invalid_request" and not runner.calls
    runner = FakeDocker(execution=_ProcessResult(0, secret.encode(), secret.encode()))
    result = run_fake(runner)
    assert secret not in result.stdout + result.stderr + caplog.text
    assert result.stdout == "[REDACTED]"
    runner = FakeDocker(snapshot={"main.py": "pass", "leak.txt": secret})
    result = run_fake(runner)
    assert not result.changed_files and result.error_code == "sandbox_protocol_error"


def test_unicode_output_is_bounded_after_decode_and_redaction():
    runner = FakeDocker(execution=_ProcessResult(0, b"\xff" * 1024))
    result = asyncio.run(runner.run("python", {"main.py": "pass"}, ["python", "main.py"],
        replace(SandboxLimits(), max_output_bytes=1024)))
    assert len(result.stdout.encode()) <= 1024 and result.stdout_truncated


def test_docker_endpoint_and_job_names_cannot_inject_remote_hosts_or_flags():
    for endpoint in ["tcp://outside:2375", "ssh://host", "unix:///run/../docker.sock", "unix:///run/docker.sock\n--privileged"]:
        with pytest.raises(ValueError):
            DockerRunner(docker_host=endpoint)
    assert container_name("attempt --privileged;$(id)").startswith("medha-sandbox-")
    assert len(container_name("attempt --privileged;$(id)")) == len("medha-sandbox-") + 40
    assert container_name("a") != container_name("b")


def test_images_are_pinned_and_runtime_installers_removed_at_build_time():
    images = Path(__file__).parents[1] / "app" / "sandbox" / "images"
    python = (images / "Dockerfile.python").read_text()
    node = (images / "Dockerfile.node").read_text()
    assert "FROM python:3.11.18-slim-bookworm" in python
    assert "FROM node:24.22.3-bookworm-slim" in node
    for needle in ["site-packages/pip*", "python3.11/ensurepip", "/usr/local/bin/pip*"]:
        assert needle in python
    for needle in ["/usr/local/lib/node_modules", "/usr/local/bin/npm", "/usr/local/bin/npx", "/usr/local/bin/corepack"]:
        assert needle in node
    assert "USER 65534:65534" in python and "USER 65534:65534" in node


def test_trusted_pipe_driver_bounds_both_streams_and_kills_output_flood():
    # These fixed benign process-driver probes test host pipe handling only.
    # Candidate scripts always use FakeDocker here or the separate Docker gates.
    async def scenario():
        for stream in ["stdout", "stderr"]:
            process = await _bounded_process([sys.executable, "-I", "-S", "-c",
                f"import sys; sys.{stream}.write('x'*1000000); sys.{stream}.flush()"],
                environment={"PATH": os.defpath}, timeout=2, max_bytes=2048)
            assert process.error == "output_limit" and process.code == 126
            assert len(process.stdout) <= 2048 and len(process.stderr) <= 2048
            assert getattr(process, stream + "_truncated")
    asyncio.run(scenario())


def test_trusted_pipe_driver_timeout_and_cancel_are_bounded():
    async def scenario():
        command = [sys.executable, "-I", "-S", "-c", "import time; time.sleep(5)"]
        timed = await _bounded_process(command, environment={"PATH": os.defpath}, timeout=0.05, max_bytes=2048)
        assert timed.code == 124 and timed.error == "timeout"
        event = asyncio.Event()
        task = asyncio.create_task(_bounded_process(command, environment={"PATH": os.defpath}, timeout=2,
            max_bytes=2048, cancel_event=event))
        await asyncio.sleep(0.02)
        event.set()
        cancelled = await asyncio.wait_for(task, 1)
        assert cancelled.code == 130 and cancelled.error == "cancelled"
    asyncio.run(scenario())


@pytest.mark.parametrize("runtime,helper", [(sys.executable, "transfer.py"), (shutil.which("node"), "transfer.cjs")])
def test_trusted_pid1_helper_exits_without_a_worker(runtime, helper):
    if runtime is None:
        pytest.skip("Node CLI unavailable for the fixed idle-helper lifetime test.")
    source = Path(__file__).parents[1] / "app" / "sandbox" / "images" / helper
    started = time.monotonic()
    # Only the fixed idle branch runs here, never the filesystem transfer or
    # candidate branch. This proves the worker-independent lifetime fuse.
    result = subprocess.run([runtime, str(source), "idle", "1"], capture_output=True, timeout=3, check=False)
    assert result.returncode == 0 and 0.8 <= time.monotonic() - started < 3
    invalid = subprocess.run([runtime, str(source), "idle", "0"], capture_output=True, timeout=3, check=False)
    assert invalid.returncode == 79
