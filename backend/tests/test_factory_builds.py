"""Build receipts, isolation, source archives and genuine sandbox verification."""
import asyncio
import base64
import io
import os
import zipfile
from dataclasses import replace

import httpx
import pytest

from app.factory import builds, verification
from app.sandbox.runner import DockerRunner, PYTHON_IMAGE, SandboxResult

WEB = {
    "server.py": """from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Home(BaseHTTPRequestHandler):
    def do_GET(self):
        page = b"<html><head><title>Build verification</title></head><body>Ready</body></html>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(page)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8080), Home).serve_forever()
""",
    "tests/__init__.py": "",
    "tests/test_server.py": """import http.client
import threading
import unittest
from http.server import ThreadingHTTPServer

from server import Home


class HomeTest(unittest.TestCase):
    def test_home_page(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), Home) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            client = http.client.HTTPConnection("127.0.0.1", server.server_port)
            try:
                client.request("GET", "/")
                response = client.getresponse()
                self.assertEqual(200, response.status)
                self.assertIn(b"<title>Build verification</title>", response.read())
            finally:
                client.close()
                server.shutdown()
                worker.join(timeout=2)
""",
}
PAYLOAD = {"files": WEB, "platforms": ["web"], "project_id": "project-A", "user_id": "user-A"}


class MeasuredRunner:
    """Test-only adapter supplies the same decoded measurements as PR9's Docker runner."""

    def __init__(self):
        self.calls = []
        self.skip = 0
        self.smoke = 0
        self.web_output = '{"observed_http":200,"startup_ms":56}'

    async def run(self, language, files, command, limits, **kwargs):
        self.calls.append((language, files, command, limits, kwargs))
        assert kwargs["discard_changes"] is True
        if kwargs.get("check_mode") == "review":
            counts = dict.fromkeys(("total", "passed", "failed", "errors", "skipped", "expected_failures",
                                    "unexpected_successes", "cancelled", "todo"), 0)
            counts.update(total=1, passed=1 - self.skip, skipped=self.skip, status="pass" if not self.skip else "inconclusive")
            return SandboxResult(0, checks={"tests": counts, "lint": {"checked_files": 3, "status": "pass"}})
        assert files["medha_factory_smoke.py"] and command == ["python", "medha_factory_smoke.py"]
        return SandboxResult(self.smoke, stdout=self.web_output)


@pytest.fixture(autouse=True)
def local_build_configuration(monkeypatch):
    for platform in builds.PLATFORMS:
        for suffix in ("URL", "TOKEN"):
            monkeypatch.delenv(f"MEDHA_FACTORY_{platform.upper()}_BUILD_{suffix}", raising=False)


@pytest.mark.parametrize("bad", [
    {"../secret": "x"}, {"/absolute": "x"}, {"README": "x", "readme": "y"},
    {"Misc/a": "x", "misc/B": "y"}, {"CON.txt": "x"}, {"data./file": "x"},
    {".git/config": "x"}, {".gItHuB/workflows/publish.yml": "x"},
    {"src/medha_factory_smoke.py": "x"}, {".env.production": "x"},
    {"bad": "content\x00binary"}, {"file": "x" * 512_001}, {},
])
def test_package_rejects_unsafe_source(bad):
    with pytest.raises(ValueError):
        builds.source_zip(bad)


def test_deterministic_archive_and_credential_boundary(monkeypatch):
    data = builds.source_zip(WEB)
    assert data == builds.source_zip(dict(reversed(WEB.items())))
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert archive.namelist() == sorted(WEB)
        assert all(archive.read(key) == body.encode() for key, body in WEB.items())
        assert all(item.date_time == (1980, 1, 1, 0, 0, 0) for item in archive.infolist())
    monkeypatch.setenv("MEDHA_FACTORY_ANDROID_BUILD_TOKEN", "unit-test-private-remote-value")
    with pytest.raises(ValueError):
        builds.source_zip({"code.py": 'value = "unit-test-private-remote-value"'})


def test_web_checks_and_download_are_bound_to_revision():
    runner = MeasuredRunner()
    outcome = asyncio.run(verification.verify(PAYLOAD, runner=runner))
    assert outcome["passed"]
    assert len(runner.calls) == 2 and runner.calls[0][1] == WEB
    artifact, = outcome["builds"]
    assert artifact["status"] == "passed" and artifact["filename"] == "web-source.zip"
    data = asyncio.run(builds.artifact_bytes(artifact, WEB, "project-A", "user-A"))
    assert builds.source_digest(data) == artifact["sha256"]
    with pytest.raises(ValueError):
        asyncio.run(builds.artifact_bytes(artifact, {**WEB, "later.md": "new"}, "project-A", "user-A"))
    assert outcome["checks"][-1]["startup_ms"] == 56


@pytest.mark.parametrize("case", ["skipped_suite", "security_failure", "startup_failure", "fake_startup", "missing_tests",
                                  "declared_dependency", "dynamic_dependency", "unsafe", "unsupported", "no_platform"])
def test_no_delivery_with_missing_or_failed_checks(case):
    payload, runner = {**PAYLOAD, "files": dict(WEB)}, MeasuredRunner()
    if case == "skipped_suite":
        runner.skip = 1
    elif case == "security_failure":
        runner.smoke = 41
    elif case == "startup_failure":
        runner.smoke = 42
    elif case == "fake_startup":
        runner.web_output = '{"success":true}'
    elif case == "missing_tests":
        del payload["files"]["tests/test_server.py"]
    elif case == "declared_dependency":
        payload["files"]["requirements.txt"] = "external-package"
    elif case == "dynamic_dependency":
        payload["files"]["pyproject.toml"] = '[project]\ndynamic = ["dependencies"]'
    elif case == "unsafe":
        payload["files"][".git/config"] = "something"
    else:
        payload["platforms"] = ["other"] if case == "unsupported" else []
    status = asyncio.run(verification.verify(payload, runner=runner))
    assert status["passed"] is False
    assert all("filename" not in item for item in status["builds"])


def test_missing_native_machine_preserves_successful_web_record():
    status = asyncio.run(verification.verify({**PAYLOAD, "platforms": ["web", "ios"]}, runner=MeasuredRunner()))
    assert not status["passed"]
    assert [record["status"] for record in status["builds"]] == ["passed", "unavailable"]
    assert status["builds"][1].keys() == {"platform", "status", "detail"}


def test_disabled_sandbox_fails_closed(monkeypatch):
    monkeypatch.setattr(verification, "settings", replace(verification.settings, sandbox_enabled=False))
    result = asyncio.run(verification.verify(PAYLOAD))
    assert not result["passed"] and result["builds"][0]["status"] == "unavailable"


@pytest.mark.parametrize("url", ["http://build.example", "https://build.example/?token=x", "https://creds@build.example"])
def test_remote_requires_credential_free_https_origin(monkeypatch, url):
    monkeypatch.setenv("MEDHA_FACTORY_MACOS_BUILD_URL", url)
    monkeypatch.setenv("MEDHA_FACTORY_MACOS_BUILD_TOKEN", "unit-test-only-token")
    with pytest.raises(builds.BuildError):
        builds.Endpoint.for_platform("macos")


def remote_fixture(monkeypatch, mode="ok"):
    platform = "android"
    monkeypatch.setenv("MEDHA_FACTORY_ANDROID_BUILD_URL", "https://builder.invalid")
    monkeypatch.setenv("MEDHA_FACTORY_ANDROID_BUILD_TOKEN", "unit-test-only-token")
    source = builds.source_zip(WEB)
    digest = builds.source_digest(source)
    key = builds.job_key(PAYLOAD["project_id"], PAYLOAD["user_id"], platform, digest)
    # The buffer represents an authenticated upstream worker's artifact, not locally built Android software.
    apk = io.BytesIO()
    with zipfile.ZipFile(apk, "w") as archive:
        archive.writestr("AndroidManifest.xml", "<manifest/>")
        archive.writestr("classes.dex", base64.b64decode("ZGV4CjAzNQ=="))
    binary = apk.getvalue()
    receipt = {"id": key, "platform": platform, "source_sha256": digest, "status": "passed",
               "artifact": {"filename": "built.apk", "sha256": builds.source_digest(binary), "size_bytes": len(binary)},
               "checks": {"tests": {"passed": 3, "failed": 0, "skipped": 0}, "build": "passed", "security": "passed",
                          "platform_tests": "passed"}}
    if mode == "foreign_job":
        receipt["id"] = builds.job_key("other-project", "other-owner", platform, digest)
    if mode == "foreign_revision":
        receipt["source_sha256"] = "0" * 64
    if mode == "wrong_platform":
        receipt["platform"] = "ios"
    if mode == "oversize":
        receipt["artifact"]["size_bytes"] = builds.MAX_ARTIFACT_BYTES + 1
    if mode == "missing_checks":
        del receipt["checks"]["platform_tests"]
    if mode == "empty_suite":
        receipt["checks"]["tests"]["passed"] = 0
    if mode == "wrong_extension":
        receipt["artifact"]["filename"] = "../unexpected.txt"
    calls = []

    def handler(request):
        assert request.url.host == "builder.invalid" and request.headers["authorization"] == "Bearer unit-test-only-token"
        assert request.url.path.startswith(f"/v1/builds/{key}")
        calls.append(request.method)
        if request.method == "PUT":
            assert request.content == source and request.headers["x-source-sha256"] == digest
            assert request.headers["x-target-platform"] == platform
            if mode == "outage":
                return httpx.Response(503)
            if mode == "timeout":
                raise httpx.ReadTimeout("simulated")
            if mode == "bad_source":
                return httpx.Response(200, json={**receipt, "status": "failed"})
            if mode == "redirect":
                return httpx.Response(302, headers={"Location": "https://other.invalid/artifact"})
            if mode == "running":
                return httpx.Response(202, json={**receipt, "status": "running"})
            return httpx.Response(200, json=receipt)
        if request.url.path.endswith("/artifact"):
            return httpx.Response(200, content=binary[:-1] if mode == "corruption" else binary)
        return httpx.Response(200, json=receipt)

    monkeypatch.setattr(builds, "_client", lambda e: httpx.AsyncClient(transport=httpx.MockTransport(handler),
                       headers={"Authorization": "Bearer " + e.token}, follow_redirects=False))
    return binary, receipt, calls


@pytest.mark.parametrize("mode", ["wrong_extension", "missing_checks", "empty_suite", "foreign_job", "foreign_revision",
                                  "wrong_platform", "corruption", "oversize", "redirect"])
def test_remote_rejects_untrusted_or_unverified_metadata(monkeypatch, mode):
    remote_fixture(monkeypatch, mode)
    result = asyncio.run(verification.verify({**PAYLOAD, "platforms": ["android"]}))
    assert result["passed"] is False
    assert "filename" not in result["builds"][0]


@pytest.mark.parametrize("mode", ["timeout", "outage", "foreign_revision", "bad_source"])
def test_infrastructure_does_not_request_a_source_repair(monkeypatch, mode):
    remote_fixture(monkeypatch, mode)
    result = asyncio.run(verification.verify({**PAYLOAD, "platforms": ["android"]}))
    expected = "failed" if mode == "bad_source" else "unavailable"
    assert not result["passed"]
    assert result["checks"][-1]["status"] == result["builds"][0]["status"] == expected
    if expected == "unavailable":
        assert result["checks"][-1]["error"]["category"] == "infrastructure"


@pytest.mark.parametrize("mode", ["ok", "running"])
def test_remote_verifies_and_rereads_bytes_under_owner_scope(monkeypatch, mode):
    data, _, calls = remote_fixture(monkeypatch, mode)
    result = asyncio.run(verification.verify({**PAYLOAD, "platforms": ["android"]}))
    assert result["passed"]
    record, = result["builds"]
    assert "GET" in calls and calls.count("PUT") == 1
    assert asyncio.run(builds.artifact_bytes(record, WEB, "project-A", "user-A")) == data
    with pytest.raises(builds.BuildError):
        asyncio.run(builds.artifact_bytes(record, WEB, "project-A", "user-B"))
    with pytest.raises(builds.BuildError):
        asyncio.run(builds.artifact_bytes(record, WEB, "project-B", "user-A"))


def test_real_container_verifies_application_and_rejects_regression():
    runner = DockerRunner(docker_host=verification.settings.sandbox_docker_host)
    if not asyncio.run(runner.available("python")):
        message = f"Requires enforced Docker cgroups and the {PYTHON_IMAGE} image."
        if os.getenv("MEDHA_REQUIRE_AGENT_DOCKER_TESTS") == "1":
            pytest.fail(message)
        pytest.skip(message)
    status = asyncio.run(verification.verify(PAYLOAD, runner=runner))
    assert status["passed"], status["checks"]
    bad = dict(WEB)
    bad["server.py"] = bad["server.py"].replace("self.send_response(200)", "self.send_response(503)")
    result = asyncio.run(verification.verify({**PAYLOAD, "files": bad}, runner=runner))
    assert result["passed"] is False
    assert result["checks"][1]["counts"]["failed"] == 1
    assert "filename" not in result["builds"][0]
