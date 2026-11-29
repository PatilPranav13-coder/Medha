"""Private, bounded document originals; names supplied by users never become paths."""
from __future__ import annotations

import hashlib
import os
import re
import stat
import uuid
from pathlib import Path

from app.core.config import settings

_KEY = re.compile(r"[0-9a-f]{32}\.bin\Z")


def storage_root() -> Path:
    root = Path(settings.storage_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    return root


def _path(key: str) -> Path:
    if not _KEY.fullmatch(key):
        raise ValueError("Invalid document storage key.")
    return storage_root() / key


def save_original(content: bytes) -> tuple[str, str]:
    if len(content) > settings.max_upload_bytes:
        raise ValueError("Document exceeds the configured storage limit.")
    key = uuid.uuid4().hex + ".bin"
    path = _path(key)
    # Exclusive creation prevents collisions and refuses existing symlinks.
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return key, hashlib.sha256(content).hexdigest()


def read_original(key: str, expected_hash: str | None) -> bytes:
    path = _path(key)
    if path.is_symlink():
        raise ValueError("Document storage integrity check failed.")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError("Document storage integrity check failed.")
        content = handle.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes or not expected_hash:
        raise ValueError("Document storage integrity check failed.")
    if hashlib.sha256(content).hexdigest() != expected_hash:
        raise ValueError("Document storage integrity check failed.")
    return content


def delete_original(key: str | None) -> None:
    if key:
        # unlink removes a symlink itself, never its destination.
        _path(key).unlink(missing_ok=True)
