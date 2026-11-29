"""Fixed tmpfs transfer helper, baked read-only into the Python sandbox image.

No application/database environment is available here. Every exported snapshot
is untrusted and validated again by the worker. Never run this helper on a host.
"""
import base64
import json
import os
import re
import signal
import stat
import sys
import time

ROOT = "/workspace"
MAX_PAYLOAD = 64 * 1024 * 1024
SEGMENT = re.compile(r"[A-Za-z0-9_.@ -]{1,120}\Z")


def path_parts(value):
    if not isinstance(value, str) or not value or len(value) > 1024:
        raise ValueError()
    parts = value.split("/")
    if len(parts) > 16 or any(part in {"", ".", ".."} or not SEGMENT.fullmatch(part) for part in parts):
        raise ValueError()
    return parts


def checked_limits(values):
    total, count, each = values
    if any(type(value) is not int for value in values) or not 1 <= total <= 32 * 1024 * 1024 or not 1 <= count <= 512 or not 1 <= each <= min(total, 8 * 1024 * 1024):
        raise ValueError()
    return total, count, each


def reap(_signal=None, _frame=None):
    try:
        while os.waitpid(-1, os.WNOHANG)[0]:
            pass
    except ChildProcessError:
        pass


def idle():
    lifetime = int(sys.argv[2])
    if not 1 <= lifetime <= 615:
        raise ValueError()
    deadline = time.monotonic() + lifetime
    signal.signal(signal.SIGCHLD, reap)
    while time.monotonic() < deadline:
        time.sleep(min(0.2, max(0, deadline - time.monotonic())))
        reap()


def quiesce():
    """Remove candidate descendants before reading a coherent bounded snapshot."""
    own = os.getpid()
    for _ in range(30):
        remaining = []
        for name in os.listdir("/proc"):
            if not name.isdigit() or int(name) in {1, own}:
                continue
            try:
                with open(f"/proc/{name}/stat", encoding="utf-8") as handle:
                    state = handle.read(4096).rsplit(") ", 1)[1][:1]
                if state == "Z":
                    continue
                os.kill(int(name), signal.SIGKILL)
                remaining.append(name)
            except ProcessLookupError:
                pass
            except FileNotFoundError:
                pass
        if not remaining:
            return
        time.sleep(0.01)
    raise ValueError()


def write():
    payload = sys.stdin.buffer.read(MAX_PAYLOAD + 1)
    if len(payload) > MAX_PAYLOAD:
        raise ValueError()
    value = json.loads(payload)
    if not isinstance(value, dict) or set(value) != {"files", "limits"} or not isinstance(value["files"], dict):
        raise ValueError()
    limits = value["limits"]
    maximum, count, each = checked_limits([limits["bytes"], limits["files"], limits["file_bytes"]])
    if len(value["files"]) > count:
        raise ValueError()
    total = 0
    root = os.open(ROOT, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for path, encoded in value["files"].items():
            parts = path_parts(path)
            if not isinstance(encoded, str) or len(encoded) > each * 2 + 8:
                raise ValueError()
            data = base64.b64decode(encoded, validate=True)
            total += len(data)
            if len(data) > each or total > maximum:
                raise ValueError()
            parent = os.dup(root)
            try:
                for part in parts[:-1]:
                    try:
                        os.mkdir(part, mode=0o700, dir_fd=parent)
                    except FileExistsError:
                        pass
                    child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
                    os.close(parent)
                    parent = child
                descriptor = os.open(parts[-1], os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent)
                with os.fdopen(descriptor, "wb") as handle:
                    handle.write(data)
            finally:
                os.close(parent)
    finally:
        os.close(root)


def read():
    maximum, count, each = checked_limits([int(item) for item in sys.argv[2:5]])
    quiesce()
    result = {}
    total = 0
    entries_seen = 0
    file_count = 0

    def walk(parent, prefix=""):
        nonlocal total, entries_seen, file_count
        with os.scandir(parent) as entries:
            for entry in entries:
                entries_seen += 1
                if entries_seen > count * 17:
                    raise ValueError()
                path = f"{prefix}/{entry.name}" if prefix else entry.name
                path_parts(path)
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISDIR(info.st_mode):
                    child = os.open(entry.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
                    try:
                        walk(child, path)
                    finally:
                        os.close(child)
                else:
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > each:
                        raise ValueError()
                    file_count += 1
                    if file_count > count:
                        raise ValueError()
                    total += info.st_size
                    if total > maximum:
                        raise ValueError()
                    if "__pycache__" in path.split("/") or path.endswith((".pyc", ".pyo")):
                        continue
                    descriptor = os.open(entry.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
                    with os.fdopen(descriptor, "rb") as handle:
                        before = os.fstat(handle.fileno())
                        data = handle.read(each + 1)
                        after = os.fstat(handle.fileno())
                    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or len(data) > each or (before.st_ino, before.st_mtime_ns, before.st_size) != (after.st_ino, after.st_mtime_ns, after.st_size):
                        raise ValueError()
                    result[path] = base64.b64encode(data).decode("ascii")
                    if len(result) > count:
                        raise ValueError()

    root = os.open(ROOT, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        walk(root)
    finally:
        os.close(root)
    sys.stdout.write(json.dumps({"files": result}, separators=(",", ":")))


if __name__ == "__main__":
    try:
        {"idle": idle, "write": write, "read": read}[sys.argv[1]]()
    except Exception:
        # Never expose raw paths, contents, or exception details in helper errors.
        raise SystemExit(79) from None
