from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from . import signup_details
from fastapi.testclient import TestClient

from app.studio.service import (MAX_FILE_BYTES, MAX_FILES, MAX_REVISIONS, MAX_STORED_BYTES,
                                append_revision, create_state, encode_state, static_preview, validate_files, validate_path)
from app.studio.template import experiment_tracker


def create(client: TestClient) -> dict:
    project = client.post("/api/projects", json={"name": "Studio research"}).json()
    response = client.post(f"/api/studio/projects/{project['id']}/apps", json={
        "name": "Battery experiments", "brief": "Track methods and observations for material experiments.",
    })
    assert response.status_code == 201, response.text
    return response.json()


def test_complete_template_has_real_runnable_tests_and_escapes_configuration(tmp_path: Path) -> None:
    files = experiment_tracker("<script>alert('x')</script>", "A user brief containing triple quotes: ''' and Python text")
    assert len(files) >= 13
    assert "<script>alert" not in files["web/index.html"]
    assert json.loads(files["project.json"])["name"] == "<script>alert('x')</script>"
    # Only the reviewed generator's original fixture is executed here. Studio
    # endpoints never run user-edited files, subprocesses, or package installers.
    for name, content in files.items():
        target = tmp_path / validate_path(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    child_env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}
    if os.name == "nt":
        # Python's asyncio loads Winsock through SystemRoot on Windows.
        child_env["SystemRoot"] = os.environ["SystemRoot"]
    result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                            cwd=tmp_path, env=child_env,
                            capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Ran 3 tests" in result.stderr


def test_source_edit_history_restore_and_zip_manifest(signed_in: TestClient) -> None:
    app = create(signed_in)
    base = f"/api/studio/apps/{app['id']}"
    original = next(item["content"] for item in app["files"] if item["path"] == "README.md")
    edited = signed_in.patch(base + "/files", json={"path": "README.md", "content": "A reviewed local notebook", "expected_revision": 1})
    assert edited.status_code == 200
    assert edited.json()["revision"] == 2
    assert edited.json()["sha256"] != app["sha256"]
    old = signed_in.get(base + "?revision=1").json()
    assert next(item["content"] for item in old["files"] if item["path"] == "README.md") == original
    assert old["current_revision"] == 2
    stale = signed_in.patch(base + "/files", json={"path": "README.md", "content": "stale edit", "expected_revision": 1})
    assert stale.status_code == 409
    restored = signed_in.post(base + "/restore", json={"revision": 1, "expected_revision": 2})
    assert restored.status_code == 200
    assert restored.json()["revision"] == 3
    assert restored.json()["sha256"] == app["sha256"]
    download = signed_in.get(base + "/export?revision=2")
    assert download.status_code == 200
    with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
        manifest = json.loads(archive.read("medha-manifest.json"))
        assert manifest["revision"] == 2
        assert archive.read("README.md") == b"A reviewed local notebook"
        for path, record in manifest["files"].items():
            content = archive.read(path)
            assert record["sha256"] == hashlib.sha256(content).hexdigest()
            assert record["bytes"] == len(content)
            assert not path.startswith("/") and ".." not in path.split("/")
    assert signed_in.get(base + "/export?revision=99").status_code == 404
    assert signed_in.get(base).json()["execution_status"] == "not_run"


def test_studio_access_is_private_for_every_read_and_mutation(signed_in: TestClient) -> None:
    app = create(signed_in)
    base = f"/api/studio/apps/{app['id']}"
    other = TestClient(signed_in.app)
    assert other.get(base).status_code == 401
    assert other.post("/api/auth/register", json=signup_details("studio-other@example.com", "another-secure-pass")).status_code == 201
    for path in (base, base + "/preview", base + "/export", f"/api/studio/projects/{app['project_id']}/apps"):
        assert other.get(path).status_code == 404
    assert other.patch(base + "/files", json={"path": "app.py", "content": "bad", "expected_revision": 1}).status_code == 404
    assert other.post(base + "/restore", json={"revision": 1, "expected_revision": 1}).status_code == 404
    assert other.post(base + "/delete-file", json={"path": "app.py", "expected_revision": 1}).status_code == 404
    assert other.delete(base).status_code == 404
    assert other.post(f"/api/studio/projects/{app['project_id']}/apps", json={"name": "Foreign", "brief": "A foreign app attempt"}).status_code == 404


@pytest.mark.parametrize("path", ["../escape.py", "/tmp/escape", "a//b", "a/../b", "a\\b", "C:boot.ini",
                                  "CON.txt", "aux", "x/.git/config", ".Git/config", "x/.", "x./a", "x/\x00", "medha-manifest.json"])
def test_source_paths_cannot_escape_or_conflict_with_archive_metadata(path: str) -> None:
    with pytest.raises(ValueError):
        validate_path(path)


def test_path_validation_is_enforced_by_api_and_text_limits_are_bytes(signed_in: TestClient) -> None:
    app = create(signed_in)
    base = f"/api/studio/apps/{app['id']}"
    for path, content in (("../escape.py", "bad"), ("web", "directory collision"), ("APP.PY", "case collision"),
                          ("large.txt", "💡" * (MAX_FILE_BYTES // 4 + 1)), ("null.txt", "\x00")):
        response = signed_in.patch(base + "/files", json={"path": path, "content": content, "expected_revision": 1})
        assert response.status_code == 422, response.text
    assert signed_in.get(base).json()["revision"] == 1
    denied = signed_in.patch(base + "/files", headers={"Origin": "https://outside.invalid"},
                             json={"path": "README.md", "content": "x", "expected_revision": 1})
    assert denied.status_code == 403


def test_preview_cannot_execute_scripts_navigate_or_fetch_resources(signed_in: TestClient) -> None:
    files = {"web/index.html": '<script>alert(1)</script><meta http-equiv="refresh" content="0;url=https://outside.invalid">'
                              '<base href="https://outside.invalid"><a href="https://outside.invalid" onclick="alert(2)">Hello</a>'
                              '<img src="https://outside.invalid/pixel"><iframe srcdoc="bad"></iframe>'
                              '<form action="https://outside.invalid"><input formaction="https://outside.invalid"></form>',
             "web/styles.css": '</style><script>alert(3)</script> @import "https://outside.invalid";'}
    preview = static_preview(files)
    assert "<script" not in preview and "<iframe" not in preview and "<img" not in preview
    assert "onclick=" not in preview and "formaction=" not in preview and "href=" not in preview
    assert 'http-equiv="refresh"' not in preview
    for rule in ("default-src 'none'", "script-src 'none'", "connect-src 'none'", "form-action 'none'", "frame-src 'none'"):
        assert rule in preview
    assert "Hello" in preview
    app = create(signed_in)
    response = signed_in.get(f"/api/studio/apps/{app['id']}/preview")
    assert response.status_code == 200
    assert response.json()["mode"] == "static_html_css"
    assert "<script" not in response.json()["html"]


def test_revision_limits_do_not_drop_old_snapshots_and_source_is_never_executed() -> None:
    state = create_state("Small notebook", "A local tracking application")
    original = state["revisions"][0]["files"]["app.py"]
    for index in range(1, MAX_REVISIONS):
        state = append_revision(state, {"app.py": f"# revision {index}"}, "Review source")
    with pytest.raises(ValueError, match="revision limit"):
        append_revision(state, {"app.py": "raise RuntimeError('never execute')"}, "Too many edits")
    assert state["revisions"][0]["files"]["app.py"] == original
    with pytest.raises(ValueError):
        validate_files({"a": "text", "a/b.py": "text"})
    with pytest.raises(ValueError, match="source files"):
        validate_files({f"file{i}.txt": "x" for i in range(MAX_FILES + 1)})
    with pytest.raises(ValueError, match="source bundle"):
        validate_files({f"file{i}.txt": "x" * MAX_FILE_BYTES for i in range(3)})
    with pytest.raises(ValueError, match="archive reached"):
        encode_state({"content": "x" * MAX_STORED_BYTES})


def test_app_limit_can_be_recovered_by_deleting_an_app(signed_in: TestClient) -> None:
    app = create(signed_in)
    path = f"/api/studio/projects/{app['project_id']}/apps"
    body = {"name": "Research notebook", "brief": "Track observations locally"}
    for _ in range(19):
        assert signed_in.post(path, json=body).status_code == 201
    assert signed_in.post(path, json=body).status_code == 409
    assert signed_in.delete(f"/api/studio/apps/{app['id']}").status_code == 204
    assert signed_in.post(path, json=body).status_code == 201


def test_add_remove_files_and_delete_app(signed_in: TestClient) -> None:
    app = create(signed_in)
    base = f"/api/studio/apps/{app['id']}"
    added = signed_in.patch(base + "/files", json={"path": "docs/notes.md", "content": "A private note", "expected_revision": 1})
    assert added.status_code == 200
    removed = signed_in.post(base + "/delete-file", json={"path": "docs/notes.md", "expected_revision": 2})
    assert removed.status_code == 200
    assert all(file["path"] != "docs/notes.md" for file in removed.json()["files"])
    assert any(file["path"] == "docs/notes.md" for file in signed_in.get(base + "?revision=2").json()["files"])
    assert signed_in.delete(base).status_code == 204
    assert signed_in.get(base).status_code == 404
