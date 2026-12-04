from __future__ import annotations

import os
from dataclasses import replace

import pytest

from app.sandbox.runner import SandboxLimits
from app.sandbox.workspace import Workspace, WorkspaceError, safe_relative_path, validate_files


@pytest.mark.parametrize("path", ["", "/etc/passwd", "../outside", "dir/../../outside", "a/../b", "./file",
    "a//b", "a/", "C:\\outside", "a\\b", "a\x00b", "a\nb", "x;echo owned", "a:" , "/".join(["a"] * 17)])
def test_workspace_rejects_unsafe_paths_before_touching_files(tmp_path, path):
    workspace = Workspace(tmp_path / "run")
    with pytest.raises(WorkspaceError):
        workspace.write(path, "content")
    with pytest.raises(WorkspaceError):
        workspace.read(path)
    assert workspace.snapshot() == {}


def test_workspace_text_roundtrip_list_hash_and_idempotent_changes(tmp_path):
    workspace = Workspace(tmp_path / "owner" / "run")
    workspace.write("src/main.py", "print('λ')\n")
    workspace.write("NOTES.md", "current plan")
    records = workspace.list()
    assert [item["path"] for item in records] == ["NOTES.md", "src/main.py"]
    assert all(len(item["sha256"]) == 64 for item in records)
    assert records[1]["bytes"] == len("print('λ')\n".encode())
    workspace.apply({"NOTES.md": "updated plan", "report.txt": "done"}, ["src/main.py"])
    workspace.apply({"NOTES.md": "updated plan", "report.txt": "done"}, ["src/main.py"])
    assert workspace.snapshot() == {"NOTES.md": "updated plan", "report.txt": "done"}
    assert workspace.read("report.txt") == "done"


def test_workspace_does_not_follow_symlink_root_or_ancestor(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "link").symlink_to(outside, target_is_directory=True)
    for path in [tmp_path / "link", tmp_path / "link" / "child"]:
        with pytest.raises(WorkspaceError):
            Workspace(path)
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize("kind", ["file_symlink", "directory_symlink", "hardlink", "fifo"])
def test_workspace_rejects_links_and_special_files_for_all_operations(tmp_path, kind):
    root = tmp_path / "run"
    workspace = Workspace(root)
    outside = tmp_path / "private.txt"
    outside.write_text("outside private value")
    path = "unsafe"
    if kind == "file_symlink":
        (root / path).symlink_to(outside)
    elif kind == "directory_symlink":
        (root / path).symlink_to(tmp_path, target_is_directory=True)
        path += "/private.txt"
    elif kind == "hardlink":
        os.link(outside, root / path)
    else:
        os.mkfifo(root / path)
    for operation in [lambda: workspace.read(path), lambda: workspace.write(path, "overwrite"), workspace.snapshot, workspace.list]:
        with pytest.raises(WorkspaceError):
            operation()
    assert outside.read_text() == "outside private value"


def test_workspace_rechecks_root_after_constructor_and_never_creates_through_a_link(tmp_path):
    root = tmp_path / "run"
    workspace = Workspace(root)
    root.rename(tmp_path / "old")
    outside = tmp_path / "outside"
    outside.mkdir()
    root.symlink_to(outside, target_is_directory=True)
    with pytest.raises(WorkspaceError):
        workspace.write("nested/file.txt", "escape")
    assert list(outside.iterdir()) == []


def test_workspace_quotas_count_utf8_bytes_and_all_pending_changes(tmp_path):
    limits = replace(SandboxLimits(), workspace_bytes=1024, max_file_bytes=700, max_files=2)
    workspace = Workspace(tmp_path / "run", limits)
    workspace.write("one", "é" * 250)
    workspace.write("two", "x" * 500)
    for changes in [{"one": "é" * 351}, {"three": "x"}, {"one": "a" * 600}]:
        with pytest.raises(WorkspaceError, match="workspace_quota"):
            workspace.apply(changes, [])
    assert workspace.snapshot() == {"one": "é" * 250, "two": "x" * 500}


def test_snapshot_rejects_external_oversized_file_and_binary_text(tmp_path):
    workspace = Workspace(tmp_path / "run", replace(SandboxLimits(), max_file_bytes=4))
    (workspace.root / "bad").write_bytes(b"12345")
    with pytest.raises(WorkspaceError, match="workspace_quota"):
        workspace.snapshot()
    (workspace.root / "bad").write_bytes(b"\xff")
    with pytest.raises(WorkspaceError):
        workspace.snapshot()


def test_snapshot_excludes_bytecode_but_rejects_unsafe_links_in_cache(tmp_path):
    workspace = Workspace(tmp_path / "run")
    (workspace.root / "__pycache__").mkdir()
    (workspace.root / "__pycache__" / "main.pyc").write_bytes(b"\xff\x00")
    workspace.write("main.py", "pass")
    assert workspace.snapshot() == {"main.py": "pass"}
    (workspace.root / "__pycache__" / "link").symlink_to(tmp_path)
    with pytest.raises(WorkspaceError):
        workspace.snapshot()


def test_ignored_bytecode_still_consumes_workspace_byte_and_file_quotas(tmp_path):
    limits = replace(SandboxLimits(), workspace_bytes=1024, max_file_bytes=800, max_files=2)
    workspace = Workspace(tmp_path / "run", limits)
    (workspace.root / "cache.pyc").write_bytes(b"\xff" * 800)
    with pytest.raises(WorkspaceError, match="workspace_quota"):
        workspace.write("main.py", "x" * 225)
    workspace.write("main.py", "pass")
    with pytest.raises(WorkspaceError, match="workspace_quota"):
        workspace.write("extra.py", "pass")
    assert workspace.snapshot() == {"main.py": "pass"}


def test_workspace_rejects_colliding_paths_before_partial_publication(tmp_path):
    workspace = Workspace(tmp_path / "run")
    workspace.write("keep", "original")
    with pytest.raises(WorkspaceError):
        workspace.apply({"new": "file", "new/child": "collision"}, ["keep"])
    assert workspace.snapshot() == {"keep": "original"}
    with pytest.raises(WorkspaceError):
        workspace.apply({"keep": "changed"}, ["keep"])
    assert workspace.read("keep") == "original"


def test_workspace_read_only_construction_does_not_create_missing_directory(tmp_path):
    target = tmp_path / "missing" / "run"
    with pytest.raises(WorkspaceError, match="workspace_not_found"):
        Workspace(target, create=False)
    assert not (tmp_path / "missing").exists()


def test_cheap_snapshot_validator_accepts_limits_and_defends_schema(tmp_path):
    limits = replace(SandboxLimits(), max_file_bytes=4)
    source = {"file.txt": "abcd"}
    validated = validate_files(source, limits)
    validated["file.txt"] = "changed"
    assert source == {"file.txt": "abcd"}
    for value in [{"file.txt": "abcde"}, {"file.txt": b"bytes"}, {"file.txt": "\ud800"}, {"file": "x", "file/child": "y"}, []]:
        with pytest.raises(WorkspaceError):
            validate_files(value, limits)
    assert safe_relative_path("src/my file.py") == "src/my file.py"
