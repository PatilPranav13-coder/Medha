"""Bounded text workspaces with descriptor-relative, no-follow file access.

The caller chooses the owner/run directory after authorization. Candidate code
never mounts this directory. The queue worker alone publishes returned changes
after checking its database lease; this module supplies filesystem validation.
"""
from __future__ import annotations

import hashlib
import os
import re
import stat
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Protocol


class WorkspaceLimits(Protocol):
    workspace_bytes: int
    max_files: int
    max_file_bytes: int


class WorkspaceError(ValueError):
    def __init__(self, code: str = "workspace_unsafe"):
        self.code = code if code in {"workspace_unsafe", "workspace_quota", "workspace_not_found", "invalid_files"} else "workspace_unsafe"
        super().__init__(self.code)


_SEGMENT = re.compile(r"[A-Za-z0-9_.@ -]{1,120}\Z")
_MAX_DEPTH = 16
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_DIRECTORY = getattr(os, "O_DIRECTORY", 0)


def safe_relative_path(value: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 1024:
        raise WorkspaceError()
    parts = value.split("/")
    if len(parts) > _MAX_DEPTH or any(part in {"", ".", ".."} or not _SEGMENT.fullmatch(part) for part in parts):
        raise WorkspaceError()
    return value


def ignored_path(path: str) -> bool:
    return "__pycache__" in path.split("/") or path.endswith((".pyc", ".pyo"))


def validate_files(files: dict[str, str], limits: WorkspaceLimits | None = None, *, max_bytes: int = 8 * 1024 * 1024,
                   max_files: int = 128, max_file_bytes: int = 1024 * 1024) -> dict[str, str]:
    """Validate the whole snapshot before a caller changes any persistent file."""
    if limits is not None:
        max_bytes, max_files, max_file_bytes = limits.workspace_bytes, limits.max_files, limits.max_file_bytes
    if not isinstance(files, dict) or len(files) > max_files:
        raise WorkspaceError("workspace_quota" if isinstance(files, dict) else "invalid_files")
    total = 0
    result: dict[str, str] = {}
    for path, content in files.items():
        safe_relative_path(path)
        if not isinstance(content, str):
            raise WorkspaceError("invalid_files")
        try:
            size = len(content.encode("utf-8"))
        except UnicodeError:
            raise WorkspaceError("invalid_files") from None
        if size > max_file_bytes:
            raise WorkspaceError("workspace_quota")
        total += size
        if total > max_bytes:
            raise WorkspaceError("workspace_quota")
        result[path] = content
    # A path cannot simultaneously be a regular file and another file's parent.
    names = set(result)
    if any("/".join(path.split("/")[:index]) in names for path in result for index in range(1, len(path.split("/")))):
        raise WorkspaceError()
    return result


class Workspace:
    def __init__(self, root: Path | str, limits: WorkspaceLimits | None = None, *, create: bool = True):
        if os.name != "posix" or not _NOFOLLOW or not _DIRECTORY:
            raise WorkspaceError()  # The secure worker boundary currently requires Linux/POSIX.
        self.root = Path(os.path.abspath(root))
        if self.root == Path("/"):
            raise WorkspaceError()
        self.max_bytes = limits.workspace_bytes if limits is not None else 8 * 1024 * 1024
        self.max_files = limits.max_files if limits is not None else 128
        self.max_file_bytes = limits.max_file_bytes if limits is not None else 1024 * 1024
        self._create = create
        with self._root_fd():
            pass

    @contextmanager
    def _root_fd(self) -> Iterator[int]:
        descriptor = os.open("/", os.O_RDONLY | _DIRECTORY | _NOFOLLOW)
        try:
            for part in self.root.parts[1:]:
                try:
                    child = os.open(part, os.O_RDONLY | _DIRECTORY | _NOFOLLOW, dir_fd=descriptor)
                except FileNotFoundError:
                    if not self._create:
                        raise WorkspaceError("workspace_not_found") from None
                    try:
                        os.mkdir(part, mode=0o700, dir_fd=descriptor)
                    except FileExistsError:
                        pass
                    child = os.open(part, os.O_RDONLY | _DIRECTORY | _NOFOLLOW, dir_fd=descriptor)
                os.close(descriptor)
                descriptor = child
            yield descriptor
        except WorkspaceError:
            raise
        except OSError:
            raise WorkspaceError() from None
        finally:
            os.close(descriptor)

    @contextmanager
    def _parent_fd(self, root_fd: int, path: str, *, create: bool = False) -> Iterator[tuple[int, str]]:
        parts = safe_relative_path(path).split("/")
        descriptor = os.dup(root_fd)
        try:
            for part in parts[:-1]:
                try:
                    child = os.open(part, os.O_RDONLY | _DIRECTORY | _NOFOLLOW, dir_fd=descriptor)
                except FileNotFoundError:
                    if not create:
                        raise WorkspaceError("workspace_not_found") from None
                    try:
                        os.mkdir(part, mode=0o700, dir_fd=descriptor)
                    except FileExistsError:
                        pass
                    child = os.open(part, os.O_RDONLY | _DIRECTORY | _NOFOLLOW, dir_fd=descriptor)
                os.close(descriptor)
                descriptor = child
            yield descriptor, parts[-1]
        except WorkspaceError:
            raise
        except OSError:
            raise WorkspaceError() from None
        finally:
            os.close(descriptor)

    def _read_at(self, parent: int, name: str) -> str:
        descriptor = -1
        try:
            # NONBLOCK prevents a raced FIFO from blocking before fstat rejects it.
            descriptor = os.open(name, os.O_RDONLY | _NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                raise WorkspaceError()
            if before.st_size > self.max_file_bytes:
                raise WorkspaceError("workspace_quota")
            with os.fdopen(descriptor, "rb", closefd=False) as handle:
                data = handle.read(self.max_file_bytes + 1)
            after = os.fstat(descriptor)
            if len(data) > self.max_file_bytes:
                raise WorkspaceError("workspace_quota")
            if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_nlink) != (after.st_ino, after.st_size, after.st_mtime_ns, after.st_nlink):
                raise WorkspaceError()
            return data.decode("utf-8", errors="strict")
        except FileNotFoundError:
            raise WorkspaceError("workspace_not_found") from None
        except (OSError, UnicodeError):
            raise WorkspaceError() from None
        finally:
            if descriptor >= 0:
                os.close(descriptor)

    def read(self, path: str) -> str:
        with self._root_fd() as root:
            with self._parent_fd(root, path) as (parent, name):
                return self._read_at(parent, name)

    def _snapshot_with_usage(self) -> tuple[dict[str, str], int, int]:
        result: dict[str, str] = {}
        entries_seen = 0
        file_count = 0
        total = 0

        def walk(descriptor: int, prefix: str = ""):
            nonlocal entries_seen, total, file_count
            with os.scandir(descriptor) as entries:
                for entry in entries:
                    entries_seen += 1
                    if entries_seen > self.max_files * (_MAX_DEPTH + 1):
                        raise WorkspaceError("workspace_quota")
                    path = f"{prefix}/{entry.name}" if prefix else entry.name
                    safe_relative_path(path)
                    info = entry.stat(follow_symlinks=False)
                    if stat.S_ISLNK(info.st_mode) or not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
                        raise WorkspaceError()
                    if stat.S_ISDIR(info.st_mode):
                        child = os.open(entry.name, os.O_RDONLY | _DIRECTORY | _NOFOLLOW, dir_fd=descriptor)
                        try:
                            walk(child, path)
                        finally:
                            os.close(child)
                    else:
                        if info.st_nlink != 1:
                            raise WorkspaceError()
                        file_count += 1
                        if file_count > self.max_files or info.st_size > self.max_file_bytes:
                            raise WorkspaceError("workspace_quota")
                        if ignored_path(path):
                            total += info.st_size
                            if total > self.max_bytes:
                                raise WorkspaceError("workspace_quota")
                            continue
                        content = self._read_at(descriptor, entry.name)
                        total += len(content.encode("utf-8"))
                        if total > self.max_bytes:
                            raise WorkspaceError("workspace_quota")
                        result[path] = content

        try:
            with self._root_fd() as root:
                walk(root)
        except OSError:
            raise WorkspaceError() from None
        return dict(sorted(result.items())), total, file_count

    def snapshot(self) -> dict[str, str]:
        return self._snapshot_with_usage()[0]

    def list(self) -> list[dict]:
        return [{"path": path, "bytes": len(content.encode("utf-8")),
                 "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()}
                for path, content in self.snapshot().items()]

    def _validate(self, files: dict[str, str]) -> dict[str, str]:
        return validate_files(files, max_bytes=self.max_bytes, max_files=self.max_files, max_file_bytes=self.max_file_bytes)

    def write(self, path: str, content: str) -> None:
        self.apply({path: content}, [])

    def apply(self, changed_files: dict[str, str], deleted_files: list[str]) -> None:
        """Idempotent publication; caller must hold its owner/run DB fencing lock.

        File replacements are atomic individually. Multi-file publication is not a
        filesystem transaction; a crash is reconciled by reapplying the recorded
        immutable result under the same fenced job identity.
        """
        changed = self._validate(changed_files)
        if not isinstance(deleted_files, list) or len(deleted_files) > self.max_files:
            raise WorkspaceError("invalid_files")
        for path in deleted_files:
            safe_relative_path(path)
        if set(changed) & set(deleted_files) or len(set(deleted_files)) != len(deleted_files):
            raise WorkspaceError("invalid_files")
        current, physical_bytes, physical_count = self._snapshot_with_usage()
        target = {path: content for path, content in current.items() if path not in deleted_files}
        target.update(changed)
        self._validate(target)
        ignored_bytes = physical_bytes - sum(len(content.encode("utf-8")) for content in current.values())
        ignored_count = physical_count - len(current)
        if ignored_bytes + sum(len(content.encode("utf-8")) for content in target.values()) > self.max_bytes or ignored_count + len(target) > self.max_files:
            raise WorkspaceError("workspace_quota")
        with self._root_fd() as root:
            for path in deleted_files:
                if path not in current:
                    continue
                with self._parent_fd(root, path) as (parent, name):
                    info = os.stat(name, dir_fd=parent, follow_symlinks=False)
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                        raise WorkspaceError()
                    os.unlink(name, dir_fd=parent)
            for path, content in changed.items():
                with self._parent_fd(root, path, create=True) as (parent, name):
                    try:
                        info = os.stat(name, dir_fd=parent, follow_symlinks=False)
                        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                            raise WorkspaceError()
                    except FileNotFoundError:
                        pass
                    temporary = f".medha-write-{uuid.uuid4().hex}"
                    descriptor = -1
                    try:
                        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW, 0o600, dir_fd=parent)
                        with os.fdopen(descriptor, "wb", closefd=False) as handle:
                            handle.write(content.encode("utf-8"))
                            handle.flush()
                            os.fsync(descriptor)
                        os.replace(temporary, name, src_dir_fd=parent, dst_dir_fd=parent)
                        os.fsync(parent)
                    except OSError:
                        raise WorkspaceError() from None
                    finally:
                        if descriptor >= 0:
                            os.close(descriptor)
                        try:
                            os.unlink(temporary, dir_fd=parent)
                        except FileNotFoundError:
                            pass
