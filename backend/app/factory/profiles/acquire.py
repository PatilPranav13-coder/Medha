"""Operator-only image build step. No project data or credentials are inputs."""
from __future__ import annotations

import base64
import hashlib
import json
import re
import tempfile
from pathlib import Path
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

APPROVED = json.loads(Path(__file__).with_name("approved.json").read_text(encoding="ascii"))
LIMIT = 8 * 1024 * 1024


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("Registry redirect denied.")


def _source(name: str) -> tuple[str, str, bytes]:
    if name not in {"typescript", "pypdf"}:
        raise ValueError("Unapproved package.")
    release = APPROVED[name]
    version = release["version"]
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("Require an exact release.")
    if name == "pypdf":
        source = release["resolved"]
        pattern = r"https://files\.pythonhosted\.org/packages/[a-f0-9]{2}/[a-f0-9]{2}/[a-f0-9]{60}/"
        pattern += re.escape(f"pypdf-{version}-py3-none-any.whl")
        if not re.fullmatch(pattern, source) or not re.fullmatch("[0-9a-f]{64}", release["sha256"]):
            raise ValueError("Unapproved wheel or hash.")
        return source, "sha256", bytes.fromhex(release["sha256"])
    url = f"https://registry.npmjs.org/typescript/-/typescript-{version}.tgz"
    if release["resolved"] != url:
        raise ValueError("Unapproved compiler source.")
    algorithm, _, encoded = release["integrity"].partition("-")
    digest = base64.b64decode(encoded, validate=True)
    if algorithm != "sha512" or len(digest) != 64:
        raise ValueError("Invalid compiler pin.")
    return url, algorithm, digest


def acquire(cache: Path, name: str = "typescript", *, opener=None) -> Path:
    url, algorithm, digest = _source(name)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / digest.hex()
    if path.is_symlink():
        raise ValueError("Invalid cache entry.")
    if path.exists():
        with path.open("rb") as stream:
            data = stream.read(LIMIT + 1)
    else:
        client = opener or build_opener(ProxyHandler({}), NoRedirect())
        with client.open(url, timeout=30) as response:
            if response.status != 200 or response.geturl() != url:
                raise ValueError("Unexpected registry response.")
            data = response.read(LIMIT + 1)
    if not data or len(data) > LIMIT or hashlib.new(algorithm, data).digest() != digest:
        raise ValueError("Dependency integrity check failed.")
    # Only verified bytes reach the extractor. Publish cache entries atomically.
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        item = Path(temp) / "verified"
        item.write_bytes(data)
        item.replace(path)
    return path


if __name__ == "__main__":
    import shutil
    import sys
    package = sys.argv[1] if len(sys.argv) == 2 else "typescript"
    path = acquire(Path("/cache"), package)
    destination = "/compiler.tgz" if package == "typescript" else "/pypdf-" + APPROVED[package]["version"] + "-py3-none-any.whl"
    shutil.copyfile(path, destination)
