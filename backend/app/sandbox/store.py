"""Immutable per-run snapshots; the database pointer is the publication boundary."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile

from app.agent.service import content_hash
from app.sandbox.runner import SandboxLimits
from app.sandbox.workspace import Workspace, validate_files


class SnapshotStore:
    def __init__(self, root: Path | str, limits: SandboxLimits | None = None):
        self.root = Path(root).absolute()
        self.limits = limits or SandboxLimits()
        Workspace(self.root, self.limits)

    def directory(self, user_id: str, run_id: str) -> Path:
        # No caller-supplied path or identifier becomes a filesystem component.
        identity = hashlib.sha256((user_id + "\0" + run_id).encode()).hexdigest()
        result = self.root / identity
        Workspace(result, self.limits)
        return result

    def snapshot(self, user_id: str, run_id: str, revision: str | None) -> dict[str, str]:
        if revision is None:
            return {}
        if not re.fullmatch(r"[a-f0-9]{64}", revision):
            raise ValueError("workspace_integrity_error")
        files = Workspace(self.directory(user_id, run_id) / revision, self.limits, create=False).snapshot()
        if content_hash(files) != revision:
            raise ValueError("workspace_integrity_error")
        return files

    def stage(self, user_id: str, run_id: str, files: dict[str, str]) -> str:
        files = validate_files(files, max_bytes=self.limits.workspace_bytes,
            max_files=self.limits.max_files, max_file_bytes=self.limits.max_file_bytes)
        digest = content_hash(files)
        directory = self.directory(user_id, run_id)
        final = directory / digest
        if final.exists():
            self.snapshot(user_id, run_id, digest)
            return digest
        temporary = Path(tempfile.mkdtemp(prefix="staging-", dir=directory))
        try:
            workspace = Workspace(temporary, self.limits)
            for path, content in files.items():
                workspace.write(path, content)
            if workspace.snapshot() != files:
                raise ValueError("workspace_integrity_error")
            os.replace(temporary, final)
            return digest
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

    def collect(self, user_id: str, run_id: str, current_revision: str | None) -> None:
        # Called under the run lock, after publication. No candidate can access
        # these directories. Refuse symlinks even in this worker-only store.
        for path in self.directory(user_id, run_id).iterdir():
            if path.name == current_revision:
                continue
            if path.is_symlink():
                raise ValueError("workspace_integrity_error")
            if path.is_dir() and (path.name.startswith("staging-") or re.fullmatch(r"[a-f0-9]{64}", path.name)):
                shutil.rmtree(path)
