"""Supported Python dependency closure, runtime pinning and real offline replay."""
import asyncio
import hashlib
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import pytest

from app.factory import builds, verification
from app.factory.profiles import acquire, registry
from app.factory.profiles.resolver import PDF_REQUIREMENT, resolve
from app.sandbox.runner import DockerRunner
from .test_factory_demo import DOCKER_REQUIRED, FIXTURES
from .test_factory_profiles import FILES, ProtocolRunner, pins
from .test_sandbox_runner import FakeDocker


def source(**extra):
    files = {key: value for key, value in FILES.items() if key not in registry.MANIFESTS}
    return {**files, **extra}


@pytest.mark.parametrize("requirements", [
    "pypdf", "pypdf==7.1.0", "pypdf>=7", "pypdf==7.*", "-r other.txt", "--index-url https://invalid.test",
    PDF_REQUIREMENT + "\n" + PDF_REQUIREMENT, PDF_REQUIREMENT + "; python_version>'3.10'",
    "pypdf @ file:///tmp/local", "pypdf[crypto]==7.2.0", "pypdf==7.2.0\\", "pypdf==7.2.0 # alternate",
])
def test_unsupported_requests_stop_before_invocation(requirements, monkeypatch):
    pins(monkeypatch)
    files = registry.prepare(source(**{"requirements.txt": requirements}), "typescript")
    runner = FakeDocker()
    outcome = asyncio.run(verification.verify({"files": files, "platforms": ["web"]}, runner=runner))
    assert not outcome["passed"] and not runner.calls
    assert outcome["checks"][-1]["error"] == {"category": "dependency"}


@pytest.mark.parametrize("declarations", [
    {"requirements.txt": PDF_REQUIREMENT, "pypdf/__init__.py": ""},
    {"requirements.txt": PDF_REQUIREMENT, "PyPDF.py": ""},
    {"pyproject.toml": "bad("},
    {"pyproject.toml": "[project]\ndynamic=['dependencies']"},
    {"pyproject.toml": "[project]\ndependencies=['pypdf==7.2.0']", "requirements.txt": PDF_REQUIREMENT},
    {"pyproject.toml": "[project]\ndependencies='pypdf==7.2.0'"},
    {"pyproject.toml": "[tool.poetry.dependencies]\nx='*'"},
])
def test_no_dynamic_resolution_or_shadowing(declarations):
    with pytest.raises(builds.BuildError):
        resolve(declarations)


def test_lock_and_runtime_selection_fail_closed(monkeypatch):
    pins(monkeypatch)
    files = registry.prepare(source(**{"requirements.txt": PDF_REQUIREMENT}), "typescript")
    resolution = registry.validate(files)
    assert resolution.pdf and "pypdf" in resolution.provenance()
    static = registry.prepare(source(**{"pyproject.toml": "[project]\ndependencies=['pypdf==7.2.0']"}), "auto")
    assert static["requirements.lock"] == files["requirements.lock"] == resolution.requirements_lock()
    assert files["requirements.lock"].endswith(acquire.APPROVED["pypdf"]["sha256"] + "\n")
    assert json.loads(files["medha.build.json"])["profiles"] == ["node_web@1", "python_pdf@1"]
    for key in ("requirements.lock", "medha.build.json", "requirements.txt"):
        with pytest.raises(builds.BuildError):
            registry.validate({**files, key: ""})
    with pytest.raises(builds.BuildError):
        registry.prepare(source(**{"requirements.lock": "mine"}), "auto")
    with pytest.raises(builds.BuildError):
        registry.validate({**FILES, "requirements.lock": files["requirements.lock"]})
    # Compiler running in a plain image cannot attest a PDF build.
    outcome = asyncio.run(verification.verify({"files": files, "platforms": ["web"]}, runner=ProtocolRunner()))
    assert outcome["builds"][0]["status"] == "unavailable"
    assert outcome["checks"][-1]["error"]["code"] == "compiler_mismatch"
    monkeypatch.delenv("MEDHA_FACTORY_PYTHON_PDF_SHA256")
    assert not asyncio.run(registry.health(FakeDocker(), include_pdf=True))["ready"]
    assert asyncio.run(registry.health(FakeDocker()))["ready"]


def test_wheel_acquisition_checks_origin_hash_and_cached_bytes(monkeypatch, tmp_path):
    release = dict(acquire.APPROVED["pypdf"])
    assert PDF_REQUIREMENT in (Path(__file__).parents[1] / "requirements.txt").read_text().splitlines()
    release["sha256"] = hashlib.sha256(b"fixture").hexdigest()
    monkeypatch.setattr(acquire, "APPROVED", {"pypdf": release})

    class Fixture:
        def open(self, url, timeout):
            assert url == release["resolved"] and timeout == 30
            response = io.BytesIO(b"fixture")
            response.geturl = lambda: url
            response.status = 200
            return response

    path = acquire.acquire(tmp_path, "pypdf", opener=Fixture())
    assert path == acquire.acquire(tmp_path, "pypdf", opener=object())
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        acquire.acquire(tmp_path, "pypdf", opener=object())
    path.unlink()
    path.symlink_to(tmp_path / "missing")
    with pytest.raises(ValueError):
        acquire.acquire(tmp_path, "pypdf", opener=object())
    release["resolved"] = release["resolved"].replace("pythonhosted.org", "example.invalid")
    with pytest.raises(ValueError, match="wheel"):
        acquire.acquire(tmp_path, "pypdf", opener=object())
    with pytest.raises(ValueError, match="Unapproved package"):
        acquire.acquire(tmp_path, "other", opener=object())


def test_image_recipe_integrity():
    images = Path(__file__).parents[1] / "app/sandbox/images"
    for name in ("node", "python", "web", "pdf"):
        first = next(row for row in (images / ("Dockerfile." + name)).read_text().splitlines() if row.startswith("FROM "))
        assert len(first.split("@sha256:")[1].split()[0]) == 64
    assert "--require-hashes" in (images / "Dockerfile.python").read_text()
    assert "--network=none" in (images / "Dockerfile.pdf").read_text()
    assert "--no-index" in (images / "Dockerfile.pdf").read_text()


@pytest.mark.skipif(not DOCKER_REQUIRED, reason="Offline PDF replay requires the strict Docker profile job.")
def test_pdf_lock_rebuilds_identical_distribution():
    files = {"tests/__init__.py": "", "requirements.txt": PDF_REQUIREMENT}
    for path in ["client.ts", "tests/client.test.mjs", "server.py", "dashboard.html", "store.py", "tests/test_user_journey.py"]:
        files[path] = (FIXTURES / (Path(path).name + ".txt")).read_text()
    files["dashboard.html"] = files["dashboard.html"].partition("<script>")[0] + (
        '<script type="module" src="/client.js"></script></body></html>')
    files["tests/test_pdf.py"] = """from io import BytesIO
import unittest

from pypdf import PdfReader, PdfWriter


class PDFTest(unittest.TestCase):
    def test_roundtrip(self):
        writer = PdfWriter()
        writer.add_blank_page(width=128, height=96)
        data = BytesIO()
        writer.write(data)
        page = PdfReader(data).pages[0]
        self.assertEqual((page.mediabox.width, page.mediabox.height), (128, 96))
"""
    prepared = registry.prepare(files, "typescript")
    records = []
    for inputs in (prepared, dict(reversed(list(prepared.items())))):
        outcome = asyncio.run(verification.verify({"files": inputs, "platforms": ["web"]}, runner=DockerRunner()))
        assert outcome["passed"], outcome["checks"]
        build, = outcome["builds"]
        assert set(build["images"]) == {"node_web@1", "python_pdf@1"}
        counts = next(c["counts"] for c in outcome["checks"] if c["name"] == "Unit and integration tests")
        assert counts["passed"] == 5
        dist = asyncio.run(builds.artifact_bytes(build, inputs, "p", "owner"))
        with ZipFile(io.BytesIO(dist)) as archive:
            assert archive.read("requirements.lock").decode() == resolve(inputs).requirements_lock()
        build.pop("outputs")
        records.append(outcome)
    assert records[0]["builds"] == [dict(records[1]["builds"][0],
                                        duration_seconds=records[0]["builds"][0]["duration_seconds"])]
    if os.getenv("MEDHA_FACTORY_DEMO_OUT"):
        target = Path(os.environ["MEDHA_FACTORY_DEMO_OUT"]) / "pdf-replay"
        target.mkdir(parents=True, exist_ok=True)
        (target / "replay.json").write_text(json.dumps({"version": 1, "inference": "recorded inputs",
                                                       "execution": "isolated Docker", "runs": records}, indent=2))
        (target / "web-build.zip").write_bytes(dist)
        (target / "source.zip").write_bytes(builds.source_zip(prepared))
