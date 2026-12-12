"""Web build adapters. Each operation receives a fresh disposable snapshot."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from app.factory.repair import test_failure
from app.factory.builds import BuildError, source_digest, source_zip
from app.factory.profiles.acquire import APPROVED
from app.factory.profiles.registry import NODE, PDF, PYTHON, TS, Profile, Stage
from app.sandbox.checks import COUNT_FIELDS
from app.sandbox.runner import SandboxResult, SandboxRunner


def check(name: str, status: str, detail: str, **measurements) -> dict:
    return {"name": name, "status": status, "detail": detail, **measurements}


def _object(result: SandboxResult) -> dict:
    try:
        obj = json.loads(result.stdout)
        return obj if isinstance(obj, dict) else {}
    except (ValueError, RecursionError):
        return {}


def _diagnostics(report: dict, files: dict, node: bool) -> list[dict]:
    output = []
    rows = report.get("diagnostics")
    if not isinstance(rows, list):
        return output
    for row in rows[:8]:
        if not isinstance(row, dict):
            continue
        path = "client.ts" if node else row.get("path")
        if not isinstance(path, str) or path not in files:
            continue
        keys = ("line", "column", "code") if node else ("line", "column")
        if all(type(row.get(k)) is int and 0 <= row[k] <= 1_000_000 for k in keys):
            output.append({"path": path, **{k: row[k] for k in keys}})
    return output


@dataclass
class WebJob:
    runner: SandboxRunner
    files: dict[str, str]
    full: bool
    progress: Callable[[str], None] | None = None
    python: Profile = PYTHON
    checks: list[dict] = field(default_factory=list)
    outputs: dict[str, str] = field(default_factory=dict)
    pins: dict[str, str] = field(default_factory=dict)

    async def invoke(self, profile: Profile, stage: Stage, inputs: dict) -> tuple[SandboxResult, dict]:
        if self.progress:
            self.progress(stage.name)
        options = {"image_id": self.pins[profile.selector]} if self.full else {}
        result = await self.runner.run(profile.runtime, inputs, list(stage.command), profile.limits,
                                       check_mode=stage.mode, discard_changes=not stage.output, **options)
        record = check(stage.name, "failed", "Execution failed.", profile=profile.selector,
                       command=list(stage.command), exit_code=result.exit_code, seconds=result.duration_seconds,
                       resources=result.resource_use)
        self.checks.append(record)
        if result.error_code or result.resource_use.get("oom_killed"):
            code = result.error_code or "out_of_memory"
            infra = code in {"sandbox_unavailable", "sandbox_cleanup_failed", "sandbox_protocol_error",
                             "sandbox_check_protocol_error", "cancelled"}
            record.update(status="unavailable" if infra else "failed",
                          detail="Worker could not run this stage." if infra else "Execution limit or input rejected.",
                          error={"category": "infrastructure" if infra else "resource", "code": code})
        elif self.full and result.resource_use.get("image_id") != self.pins[profile.selector]:
            record.update(status="unavailable", detail="Missing required image evidence.",
                          error={"category": "infrastructure", "code": "image_mismatch"})
        return result, record

    async def compile(self, profile: Profile) -> bool:
        stage = profile.stages[0]
        node = profile == NODE
        inputs = {"client.ts": self.files["client.ts"]} if node else {
            p: v for p, v in self.files.items() if p.endswith(".py")}
        helper = "compile.cjs" if node else "compile_python.py"
        inputs[stage.command[1]] = Path(__file__).with_name(helper).read_text(encoding="utf-8")
        result, row = await self.invoke(profile, stage, inputs)
        if "error" in row:
            return False
        report = _object(result)
        diagnostics = _diagnostics(report, self.files, node)
        row.update(compiler=profile.compiler, diagnostics=diagnostics)
        expected_pdf = APPROVED["pypdf"]["version"] if profile == PDF else None
        if (report.get("version") != (TS if node else "3.11.18") or report.get("pypdf") != expected_pdf):
            row.update(status="unavailable", detail="Compiler identity could not be verified.",
                       error={"category": "infrastructure", "code": "compiler_mismatch"})
            return False
        if (result.exit_code or report.get("diagnostics") != [] or report.get("unsupported")
                or result.deleted_files or set(result.changed_files) != ({stage.output} if stage.output else set())):
            detail = "Resolve compiler diagnostics. Use a single client module without imports." if node else "Correct Python syntax."
            row.update(detail=detail, error={"category": "compilation" if node else "syntax", "locations": diagnostics})
            return False
        if stage.output:
            asset = result.changed_files[stage.output]
            try:
                if not asset.strip():
                    raise BuildError("Empty output.")
                source_zip({**self.files, **result.changed_files})
            except ValueError:
                row.update(detail="Compiled output failed archive checks.", error={"category": "artifact"})
                return False
            self.outputs = result.changed_files
            row["output_sha256"] = source_digest(asset.encode())
        row.update(status="passed", detail=profile.compiler + " compiled the submitted sources.")
        return True

    async def tests(self, profile: Profile) -> bool:
        stage = profile.stages[1]
        files = {**self.files, **self.outputs}
        if profile == NODE:
            files = {p: files[p] for p in ("client.js", "tests/client.test.mjs", "package.json")}
        result, row = await self.invoke(profile, stage, files)
        if "error" in row:
            return False
        tests = (result.checks or {}).get("tests", {})
        ok = (tests.get("status") == "pass" and tests.get("total", 0) > 0 and tests.get("total") == tests.get("passed")
              and all(tests.get(k) == 0 for k in COUNT_FIELDS[2:]))
        row.update(counts=tests, detail="Measured by " + ("node:test." if profile == NODE else "unittest."))
        if ok and result.exit_code == 0:
            row["status"] = "passed"
        else:
            row.update(error=test_failure(result.stderr, files, profile.runtime),
                       detail="Require a successful exit and nonempty suite without skips or failures.")
        if profile.runtime == "python":
            lint = (result.checks or {}).get("lint", {})
            passed = lint.get("status") == "pass"
            self.checks.append(check("Static analysis", "passed" if passed else "failed", "Pinned Ruff correctness rules.",
                                     files=lint.get("checked_files", 0), **({} if passed else {"error": {"category": "lint"}})))
            ok = ok and passed
        return ok and result.exit_code == 0

    async def probe(self) -> bool:
        stage = self.python.stages[2]
        script = Path(__file__).parents[1].joinpath("web_probe.py").read_text(encoding="utf-8")
        if self.full:
            script = script.replace("FULL_STACK = False", "FULL_STACK = True", 1)
        inputs = {**self.files, **self.outputs, stage.command[1]: script}
        result, row = await self.invoke(self.python, stage, inputs)
        if "error" in row:
            return False
        secure = result.exit_code in (0, 42, 43)
        self.checks.insert(-1, check("Security scan", "passed" if secure else "failed",
                                     "Selected Ruff rules for unsafe evaluation, SQL, TLS, shell and templating.",
                                     **({} if secure else {"error": {"category": "security"}})))
        sample = _object(result)
        ms = sample.get("startup_ms")
        if not secure:
            row.update(status="skipped", detail="Security prerequisite did not pass.")
            return False
        if (result.exit_code or sample.get("observed_http") != 200 or type(ms) is not int or not 0 <= ms <= 10_000
                or self.full and (sample.get("api_status") != 200 or
                                  sample.get("asset_sha256") != source_digest(self.outputs["client.js"].encode()))):
            row.update(detail="Check GET / and its title." + (
                " Check the module tag, /client.js bytes and /api/health JSON." if self.full else ""),
                error={"category": "api" if result.exit_code == 43 else "startup"})
            return False
        row.update(status="passed", detail="Observed HTML with a title at GET /.", observed_http=200, startup_ms=ms)
        if self.full:
            row.update(api_status=200, asset_sha256=sample["asset_sha256"],
                       detail="Observed HTML loading the compiled module, matching asset bytes and healthy JSON API.")
        return True

    async def execute(self) -> bool:
        if self.full:
            try:
                self.pins = {p.selector: p.image_id() for p in (NODE, self.python)}
            except BuildError as error:
                self.checks.append(check("Runtime images", "unavailable", str(error), error={"category": "infrastructure"}))
                return False
            if not (await self.compile(NODE) and await self.compile(self.python) and await self.tests(NODE)):
                return False
        if not await self.tests(self.python):
            self.checks.append(check("HTTP startup", "skipped", "A prerequisite did not pass."))
            return False
        return await self.probe()
