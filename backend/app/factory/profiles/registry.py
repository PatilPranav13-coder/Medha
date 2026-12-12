"""Trusted capability catalogue. Only public selectors cross the planning boundary."""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from types import MappingProxyType

from app.factory.builds import BuildError, checked_files
from app.factory.profiles.acquire import APPROVED
from app.sandbox.runner import PYTHON_IMAGE, DockerRunner, SandboxLimits


@dataclass(frozen=True, slots=True)
class Stage:
    name: str
    command: tuple[str, ...]
    mode: str | None = None
    output: str | None = None


@dataclass(frozen=True, slots=True)
class Profile:
    name: str
    version: int
    image: str
    runtime: str
    languages: tuple[str, ...]
    compiler: str
    libraries: tuple[str, ...]
    allowed_dependencies: tuple[str, ...]
    limits: SandboxLimits
    stages: tuple[Stage, ...]
    network: str = "none"

    @property
    def selector(self) -> str:
        return f"{self.name}@{self.version}"

    def image_id(self) -> str:
        value = os.environ.get(f"MEDHA_FACTORY_{self.name.upper()}_SHA256", "")
        if not re.fullmatch(r"sha256:[a-f0-9]{64}", value):
            raise BuildError("Missing or invalid operator image ID for " + self.selector)
        return value


TS = APPROVED["typescript"]["version"]
NODE = Profile("node_web", 1, "medha-sandbox-web:1", "node", ("TypeScript", "JavaScript"),
               "TypeScript " + TS, ("Node.js 24.22.3 built-ins", "DOM"), ("typescript@" + TS,),
               SandboxLimits(timeout_seconds=35, memory_mb=512), (
                   Stage("TypeScript compilation", ("node", "medha_factory_compile.cjs"), output="client.js"),
                   Stage("Client tests", ("node", "--test", "tests/client.test.mjs"), "tests")))
PYTHON = Profile("python_app", 1, PYTHON_IMAGE, "python", ("Python", "SQL"), "CPython 3.11.18",
                 ("standard library", "SQLite", "Ruff 0.17.6"), (), SandboxLimits(timeout_seconds=25), (
                     Stage("Python compilation", ("python", "medha_factory_compile.py")),
                     Stage("Unit and integration tests", ("python", "-m", "unittest", "discover", "-s", "tests", "-t", "."), "review"),
                     Stage("HTTP startup", ("python", "medha_factory_smoke.py"))))
REGISTRY = MappingProxyType({profile.selector: profile for profile in (NODE, PYTHON)})
CLIENT = {"client.ts", "tests/client.test.mjs"}
MANIFEST = {"version": 1, "profiles": list(REGISTRY), "entry": "server.py", "client": "client.ts",
            "asset": "client.js", "port": 8080, "health": "/api/health"}
PACKAGE = {"private": True, "type": "module", "devDependencies": {"typescript": TS}}
LOCK = {"lockfileVersion": 3, "requires": True, "packages": {
    "": {"devDependencies": PACKAGE["devDependencies"]},
    "node_modules/typescript": {**APPROVED["typescript"], "dev": True}}}
MANIFESTS = {"medha.build.json": MANIFEST, "package.json": PACKAGE, "package-lock.json": LOCK}
CONTRACT = (
    f"For a TypeScript web app use {NODE.selector} and {PYTHON.selector}. Assign client.ts (single strict ES2022 "
    "browser module with exported functions, no imports, guard DOM access in Node) and tests/client.test.mjs "
    "(node:test importing ../client.js). The builder supplies medha.build.json, package.json, package-lock.json "
    'and compiled client.js. Never assign those files. Serve <script type="module" src="/client.js"></script> '
    'in the home page, the exact client.js as JavaScript and GET /api/health as JSON {"ok":true}. '
    "Use only standard Python, HTML, CSS, JSON, Markdown and these client files. No additional packages."
)


def catalog() -> list[dict]:
    return [dict(asdict(profile), selector=profile.selector) for profile in REGISTRY.values()]


def uses_client(paths) -> bool:
    return any(path.lower().endswith((".ts", ".tsx", ".mts", ".cts")) or
               path.lower().split("/")[-1] in MANIFESTS or path == "tests/client.test.mjs" for path in paths)


def prepare(files: dict[str, str], requested: str) -> dict[str, str]:
    if requested != "typescript" and not uses_client(files):
        return files
    # The coordinator owns these paths. Models never need to reproduce integrity strings.
    if set(files) & (MANIFESTS.keys() | {"client.js"}):
        raise BuildError("reserved_file_path")
    return checked_files({**files, **{path: json.dumps(data, sort_keys=True, indent=2) + "\n"
                                      for path, data in MANIFESTS.items()}})


def _unique(pairs: list[tuple]) -> dict:
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise ValueError("duplicate_key")
    return obj


def validate(files: dict[str, str]) -> None:
    if not CLIENT <= files.keys():
        raise BuildError("Include client.ts and tests/client.test.mjs.")
    for path, expected in MANIFESTS.items():
        try:
            value = json.loads(files[path], object_pairs_hook=_unique)
            if json.dumps(value, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True):
                raise ValueError("policy_mismatch")
        except (KeyError, ValueError, RecursionError):
            raise BuildError("Missing or unapproved " + path + ". Restore the reviewed profile manifest.") from None
    for path in files:
        if path in MANIFESTS or path in CLIENT or path in {"requirements.txt", "pyproject.toml"}:
            continue
        if (path.lower().split("/")[-1] in MANIFESTS.keys() | {"tsconfig.json", "jsconfig.json", "setup.py"}
                or "node_modules" in path.lower().split("/")
                or not path.endswith((".py", ".css", ".html", ".json", ".md"))):
            raise BuildError("Unsupported source type, dependency configuration or reserved output.")


async def health(runner: DockerRunner) -> dict:
    records = []
    for profile in REGISTRY.values():
        try:
            pin = profile.image_id()
            ready = await runner.available(profile.runtime, image_id=pin)
        except BuildError:
            pin, ready = None, False
        records.append({"profile": profile.selector, "image": profile.image, "image_id": pin, "ready": ready})
    return {"ready": all(row["ready"] for row in records), "profiles": records}


if __name__ == "__main__":
    import asyncio
    from app.core.config import settings
    report = asyncio.run(health(DockerRunner(docker_host=settings.sandbox_docker_host)))
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["ready"] else 1)
