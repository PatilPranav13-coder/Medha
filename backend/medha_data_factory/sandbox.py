"""Run an explicitly approved command against a bounded immutable snapshot."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import subprocess
import tempfile
import uuid
from pathlib import Path

from evals.capability.sandbox import _run_bounded_process


def snapshot(root: Path, destination: Path) -> str:
    if root.is_symlink() or "," in str(root) or not root.is_dir():
        raise ValueError("invalid source directory")
    manifest = {}
    total = 0
    seen = 0
    for folder, dirs, names, directory_fd in os.fwalk(root, follow_symlinks=False):
        seen += len(dirs) + len(names)
        if seen > 1000:
            raise ValueError("workspace entry limit")
        for name in dirs:
            if not stat.S_ISDIR(os.stat(name, dir_fd=directory_fd, follow_symlinks=False).st_mode):
                raise ValueError("workspace directory link")
        for name in names:
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("workspace links or special files")
            with os.fdopen(os.open(name, flags, dir_fd=directory_fd), "rb") as stream:
                opened = os.fstat(stream.fileno())
                if (
                    not stat.S_ISREG(opened.st_mode)
                    or opened.st_nlink != 1
                    or (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino)
                ):
                    raise ValueError("source changed")
                total += opened.st_size
                if total > 8_000_000:
                    raise ValueError("workspace byte limit")
                data = stream.read(opened.st_size + 1)
            if len(data) != opened.st_size:
                raise ValueError("source changed")
            relative = (Path(folder) / name).relative_to(root)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            target.chmod(0o444)
            manifest[str(relative)] = hashlib.sha256(data).hexdigest()
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def worker_limits_available() -> bool:
    query = "{{.CgroupDriver}} {{.MemoryLimit}} {{.CPUCfsQuota}} {{.PidsLimit}} {{.SwapLimit}}"
    try:
        code, output = _run_bounded_process(["docker", "info", "--format", query], "", 5)
    except OSError:
        return False
    fields = output.strip().split()
    return code == 0 and len(fields) == 5 and fields[0] in {"systemd", "cgroupfs"} and fields[1:] == ["true"] * 4


def verify_in_docker(
    repo_path: Path,
    image: str,
    command: str,
    *,
    timeout_seconds: int = 180,
    memory_limit: str = "1g",
    cpus: str = "1",
    pids_limit: int = 128,
    bound_files: dict[str, str] | None = None,
) -> dict:
    approved = os.environ.get("MEDHA_VERIFICATION_IMAGES", "").split(",")
    if image not in approved or not re.fullmatch(r"[a-z0-9][a-z0-9._/:-]*@sha256:[0-9a-f]{64}", image):
        raise ValueError("approved immutable verification image required")
    if not command.strip() or not 1 <= timeout_seconds <= 1800 or not 16 <= pids_limit <= 512:
        raise ValueError("invalid execution budget")
    if memory_limit not in {"128m", "256m", "512m", "1g"} or cpus not in {"0.25", "0.5", "1", "2"}:
        raise ValueError("invalid resource limit")
    name = "medha-factory-" + uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as directory:
        frozen = Path(directory)
        tree = snapshot(repo_path, frozen)
        for name, expected in (bound_files or {}).items():
            path = Path(name)
            if path.is_absolute() or ".." in path.parts or not (frozen / path).is_file():
                raise ValueError("expected verification file missing from snapshot")
            if hashlib.sha256((frozen / path).read_bytes()).hexdigest() != expected:
                raise ValueError("verification file does not match reviewed content")
        frozen.chmod(0o755)
        for child in frozen.rglob("*"):
            if child.is_dir():
                child.chmod(0o555)
        args = [
            "docker",
            "run",
            "--name",
            name,
            "--rm",
            "--pull=never",
            "--network=none",
            "--read-only",
            "--user=65534:65534",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--memory=" + memory_limit,
            "--memory-swap=" + memory_limit,
            "--cpus=" + cpus,
            "--pids-limit=" + str(pids_limit),
            "--log-driver=none",
            "--ulimit",
            "core=0:0",
            "--tmpfs",
            "/work:rw,nosuid,nodev,size=32m,uid=65534,gid=65534",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,nodev,size=16m,uid=65534,gid=65534",
            "--mount",
            f"type=bind,src={frozen},dst=/input,readonly",
            "--workdir",
            "/work",
            "--entrypoint",
            "/bin/sh",
            image,
            "-c",
            "cp -R /input/. /work/ && chmod -R u+w /work && " + command,
        ]
        available = worker_limits_available()
        try:
            code, output = _run_bounded_process(args, "", timeout_seconds) if available else (125, "")
        except (FileNotFoundError, OSError):
            code, output = 125, ""
        finally:
            try:
                subprocess.run(
                    ["docker", "rm", "-f", name],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass
            for child in frozen.rglob("*"):
                if child.is_dir():
                    child.chmod(0o755)
    return dict(
        status={0: "passed", 124: "timeout", 125: "unavailable", 126: "output_or_execution_limit"}.get(code, "failed"),
        exit_code=code,
        worker_limits_available=available,
        blocker=None if available else "docker_unavailable_or_resource_controls_missing",
        output_sha256=hashlib.sha256(output.encode()).hexdigest(),
        image=image,
        command=command,
        tree_sha256=tree,
        timeout_seconds=timeout_seconds,
        network_enabled=False,
        source_mount_read_only=True,
        repository_code_executed=available and code in (0, 1),
    )
