"""Bounded, deterministic source packaging and digest-bound remote build receipts."""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import re
import time
import zipfile
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

from app.gateway.security import redact, validate_endpoint
from app.sandbox.workspace import validate_files

PLATFORMS = frozenset({"web", "android", "ios", "macos", "windows"})
MAX_SOURCE_FILES = 120
MAX_SOURCE_BYTES = 4_000_000
MAX_SOURCE_FILE_BYTES = 512_000
MAX_ARTIFACT_BYTES = 64 * 1024 * 1024
MAX_RECEIPT_BYTES = 65_536
_REMOTE_EXTENSIONS = {
    "web": (".zip",), "android": (".apk", ".aab"), "ios": (".ipa",),
    "macos": (".dmg", ".pkg", ".zip"), "windows": (".exe", ".msi", ".msix", ".zip"),
}
_RESERVED = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?$", re.IGNORECASE)
_DIGEST = re.compile(r"[a-f0-9]{64}\Z")
_FILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_. -]{0,100}\Z")


class BuildError(ValueError):
    """Messages contain no generated source, credentials or remote response bodies."""


def checked_files(files: dict[str, str]) -> dict[str, str]:
    checked = validate_files(files, max_bytes=MAX_SOURCE_BYTES, max_files=MAX_SOURCE_FILES,
                             max_file_bytes=MAX_SOURCE_FILE_BYTES)
    if not checked:
        raise BuildError("The source tree is empty.")
    names: dict[str, str] = {}
    token_names = tuple(f"MEDHA_FACTORY_{p.upper()}_BUILD_TOKEN" for p in PLATFORMS)
    for path, source in checked.items():
        parts = path.split("/")
        for i, part in enumerate(parts):
            folded = part.casefold()
            if (folded in {".git", ".github", ".env", ".ssh", "__pycache__"} or
                    folded.startswith(("medha_factory_", ".env.")) and folded != ".env.example" or
                    part.endswith((" ", ".")) or _RESERVED.fullmatch(part)):
                raise BuildError("The source contains a reserved path.")
            prefix = "/".join(parts[:i + 1])
            if names.setdefault(prefix.casefold(), prefix) != prefix:
                raise BuildError("Source paths collide on a case-insensitive filesystem.")
        if "\x00" in source or redact(path, token_names) != path or redact(source, token_names) != source:
            raise BuildError("The source contains binary content or credential material.")
    return checked


def source_zip(files: dict[str, str]) -> bytes:
    checked = checked_files(files)
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(checked):
            entry = zipfile.ZipInfo(path, date_time=(1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, checked[path].encode(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    return stream.getvalue()


def source_digest(source: bytes) -> str:
    return hashlib.sha256(source).hexdigest()


def job_key(project_id: str, user_id: str, platform: str, digest: str) -> str:
    data = json.dumps([project_id, user_id, platform, digest], separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Endpoint:
    url: str
    token: str

    @staticmethod
    def for_platform(platform: str) -> Endpoint | None:
        if platform not in PLATFORMS:
            raise BuildError("Unsupported build platform.")
        prefix = "MEDHA_FACTORY_" + platform.upper() + "_BUILD_"
        url, token = os.getenv(prefix + "URL", ""), os.getenv(prefix + "TOKEN", "")
        if not url and not token:
            return None
        if not url or not token or len(token) > 4096 or any(ord(c) <= 32 or ord(c) > 126 for c in token):
            raise BuildError("The remote build endpoint and bearer token must both be configured.")
        try:
            url = validate_endpoint(url)
        except ValueError:
            raise BuildError("The remote build URL is invalid.") from None
        if urlsplit(url).scheme != "https":
            raise BuildError("Remote build services require HTTPS.")
        return Endpoint(url, token)


async def _bytes(client: httpx.AsyncClient, method: str, url: str, cap: int,
                 headers: dict | None = None, data: bytes | None = None) -> bytes:
    async with client.stream(method, url, headers=headers, content=data) as response:
        if response.status_code not in {200, 201, 202}:
            raise BuildError(f"Remote worker returned HTTP {response.status_code}.")
        result = bytearray()
        async for part in response.aiter_bytes(chunk_size=65_536):
            if len(result) + len(part) > cap:
                raise BuildError("Remote build output exceeded the configured size bound.")
            result.extend(part)
    return bytes(result)


def _client(endpoint: Endpoint):
    return httpx.AsyncClient(headers={"Authorization": "Bearer " + endpoint.token, "Accept-Encoding": "identity"},
                             timeout=httpx.Timeout(15, connect=5), trust_env=False, follow_redirects=False)


def _receipt(data: bytes, key: str, platform: str, digest: str) -> dict:
    try:
        record = json.loads(data)
    except (UnicodeError, ValueError, RecursionError):
        raise BuildError("The build worker returned an invalid receipt.") from None
    if (not isinstance(record, dict) or record.get("id") != key or record.get("platform") != platform or
            record.get("source_sha256") != digest or
            record.get("status") not in ("queued", "running", "failed", "passed", "unavailable")):
        raise BuildError("The build receipt does not match this job, platform and source revision.")
    return record


def _artifact_info(record: dict) -> dict:
    blob = record.get("artifact")
    name = blob.get("filename") if isinstance(blob, dict) else None
    if (not isinstance(name, str) or not _FILE_NAME.fullmatch(name) or _RESERVED.fullmatch(name) or
            not name.lower().endswith(_REMOTE_EXTENSIONS[record["platform"]]) or
            not isinstance(blob.get("sha256"), str) or not _DIGEST.fullmatch(blob["sha256"]) or
            type(blob.get("size_bytes")) is not int or not 0 < blob["size_bytes"] <= MAX_ARTIFACT_BYTES):
        raise BuildError("Remote artifact metadata is invalid.")
    return {key: blob[key] for key in ("filename", "size_bytes", "sha256")}


def _checks(record: dict) -> list[dict]:
    values = record.get("checks")
    if not isinstance(values, dict):
        raise BuildError("The build worker omitted measured check evidence.")
    counts = values.get("tests")
    fields = ("passed", "failed", "skipped")
    if not isinstance(counts, dict) or any(type(counts.get(k)) is not int or not 0 <= counts[k] <= 100_000 for k in fields):
        raise BuildError("The build worker omitted test counts.")
    if counts["passed"] == 0 or counts["failed"] or counts["skipped"]:
        raise BuildError("The remote test suite did not fully pass.")
    required = ("build", "security", "startup") if record["platform"] == "web" else ("build", "security", "platform_tests")
    if any(values.get(name) != "passed" for name in required):
        raise BuildError("The worker did not attest all required checks.")
    return [{"name": "tests", "status": "passed", "detail": f"{counts['passed']} remote tests passed."},
            *[{"name": name, "status": "passed", "detail": "Verified by the configured platform worker."} for name in required]]


async def _artifact(client: httpx.AsyncClient, endpoint: Endpoint, key: str, info: dict) -> bytes:
    payload = await _bytes(client, "GET", f"{endpoint.url}/v1/builds/{key}/artifact", info["size_bytes"])
    if not payload or len(payload) != info["size_bytes"] or source_digest(payload) != info["sha256"]:
        raise BuildError("Remote artifact bytes failed their size or SHA-256 check.")
    return payload


async def remote_build(endpoint: Endpoint, platform: str, source: bytes, project_id: str, user_id: str) -> dict:
    digest = source_digest(source)
    key = job_key(project_id, user_id, platform, digest)
    url = f"{endpoint.url}/v1/builds/{key}"
    started = time.monotonic()
    async with _client(endpoint) as client:
        data = await _bytes(client, "PUT", url, MAX_RECEIPT_BYTES, data=source,
                            headers={"Content-Type": "application/zip", "X-Source-Sha256": digest, "X-Target-Platform": platform})
        record = _receipt(data, key, platform, digest)
        while record["status"] in ("queued", "running"):
            if time.monotonic() - started > 100:
                raise BuildError("The native build is pending. Retry verification to resume the same job.")
            await asyncio.sleep(2)
            record = _receipt(await _bytes(client, "GET", url, MAX_RECEIPT_BYTES), key, platform, digest)
        if record["status"] != "passed":
            return {"platform": platform, "status": record["status"], "detail": "The configured worker did not pass this build."}
        checks, info = _checks(record), _artifact_info(record)
        await _artifact(client, endpoint, key, info)
    return {**info, "source_sha256": digest, "platform": platform, "status": "passed", "job_id": key,
            "provider": "remote", "checks": checks, "duration_seconds": round(time.monotonic() - started, 3)}


def distribution(build: dict, files: dict[str, str]) -> bytes:
    outputs = build.get("outputs")
    if (not isinstance(outputs, dict) or set(outputs) != {"client.js"} or "client.js" in files
            or not isinstance(outputs["client.js"], str) or not outputs["client.js"].strip()
            or source_digest(outputs["client.js"].encode()) != build.get("asset_sha256")):
        raise BuildError("Compiled output is missing or changed.")
    data = source_zip({**files, **outputs})
    if source_digest(data) != build.get("sha256") or len(data) != build.get("size_bytes"):
        raise BuildError("The compiled distribution failed its integrity check.")
    return data


async def artifact_bytes(build: dict, files: dict[str, str], project_id: str, user_id: str) -> bytes:
    if build.get("status") != "passed":
        raise BuildError("This build has no verified artifact.")
    source = source_zip(files)
    digest = source_digest(source)
    if build.get("source_sha256") != digest:
        raise BuildError("The artifact belongs to a different source revision.")
    platform = build.get("platform")
    if platform == "web" and build.get("provider") == "profiles":
        return distribution(build, files)
    if platform == "web" and build.get("provider") == "local":
        if len(source) != build.get("size_bytes") or digest != build.get("sha256"):
            raise BuildError("The web distribution failed its integrity check.")
        return source
    endpoint = Endpoint.for_platform(platform)
    key = job_key(project_id, user_id, platform, digest)
    if not endpoint or build.get("provider") != "remote" or key != build.get("job_id"):
        raise BuildError("The artifact is unavailable for this project.")
    info = _artifact_info({"platform": platform, "artifact": build})
    try:
        async with _client(endpoint) as client:
            return await _artifact(client, endpoint, key, info)
    except httpx.HTTPError:
        raise BuildError("The artifact service is unavailable.") from None
