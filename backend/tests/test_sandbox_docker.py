"""Actual Linux Docker isolation gates; never fall back to executing on the host.

Run on the intended worker host after building both pinned sandbox images:
    python -m pytest backend/tests/test_sandbox_docker.py -v -rs

These checks require an existing local Docker daemon and local images. Discovery
never pulls an image, starts a daemon, installs a package, or contacts a provider.
The resource probes are deliberately bounded even if a container limit regresses.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import time
import unittest
import uuid
from pathlib import Path

from app.sandbox import runner as sandbox
from app.sandbox.runner import NODE_IMAGE, PYTHON_IMAGE, SandboxLimits, container_name


DOCKER = shutil.which("docker")
DOCKER_HOST = os.environ.get("MEDHA_SANDBOX_DOCKER_HOST", "unix:///var/run/docker.sock")


def _docker(*arguments: str, timeout: float = 5) -> subprocess.CompletedProcess:
    return subprocess.run([DOCKER, "--host", DOCKER_HOST, *arguments],
                          capture_output=True, text=True, check=False, timeout=timeout)


def _docker_gate() -> tuple[bool, str]:
    if not DOCKER:
        return False, "PENDING OWNER RUN: Docker CLI is unavailable; no candidate code was executed."
    if not DOCKER_HOST.startswith("unix:///"):
        return False, "PENDING OWNER RUN: Docker gates require a local Unix socket on the worker host."
    try:
        result = _docker("info", "--format", "{{json .}}")
        if result.returncode != 0:
            return False, "PENDING OWNER RUN: local Docker daemon is unavailable or inaccessible."
        if json.loads(result.stdout).get("OSType") != "linux":
            return False, "PENDING OWNER RUN: these sandbox images and isolation gates require Linux Docker."
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return False, "PENDING OWNER RUN: Docker daemon readiness could not be established."
    return True, ""


DOCKER_READY, DOCKER_REASON = _docker_gate()


def _image_gate(image: str) -> tuple[bool, str]:
    if not DOCKER_READY:
        return False, DOCKER_REASON
    try:
        result = _docker("image", "inspect", image)
        if result.returncode == 0:
            return True, ""
    except (OSError, subprocess.TimeoutExpired):
        pass
    return False, f"PENDING OWNER RUN: build local pinned image {image}; tests never pull images."


PYTHON_READY, PYTHON_REASON = _image_gate(PYTHON_IMAGE)
NODE_READY, NODE_REASON = _image_gate(NODE_IMAGE)


def _enforce_required_docker_tests():
    if os.environ.get("MEDHA_REQUIRE_AGENT_DOCKER_TESTS") != "1":
        return
    missing = {reason for ready, reason in ((PYTHON_READY, PYTHON_REASON), (NODE_READY, NODE_REASON)) if not ready}
    if missing:
        raise RuntimeError("MEDHA_REQUIRE_AGENT_DOCKER_TESTS=1 forbids skipped Docker gates: " + " ".join(sorted(missing)))


# Dedicated Docker CI must fail collection if its daemon/image setup broke. Local
# development remains explicitly skip-gated and never installs missing tooling.
_enforce_required_docker_tests()


class _DockerCase(unittest.IsolatedAsyncioTestCase):
    language = "python"

    async def asyncSetUp(self):
        self.runner = sandbox.DockerRunner(docker_binary=DOCKER, docker_host=DOCKER_HOST)
        self.directory = tempfile.TemporaryDirectory(prefix="medha-sandbox-gate-")
        self.workspace = Path(self.directory.name) / "workspace"
        self.workspace.mkdir()
        self.jobs: list[str] = []
        self.assertTrue(await self.runner.available(self.language),
                        "Docker/image exists, but required sandbox resource controls are unavailable.")

    async def asyncTearDown(self):
        try:
            for job_id in self.jobs:
                await self.runner.cancel(job_id)
                # A failing removal assertion must not leave a test container behind.
                # Names are generated solely from this test's random job IDs.
                await asyncio.to_thread(_docker, "rm", "-f", container_name(job_id))
        finally:
            self.directory.cleanup()

    def _new_job(self) -> str:
        job_id = str(uuid.uuid4())
        self.jobs.append(job_id)
        return job_id

    async def _assert_removed(self, job_id: str):
        name = container_name(job_id)
        result = await asyncio.to_thread(_docker, "ps", "--all", "--filter", f"name=^/{name}$",
                                         "--format", "{{.Names}}")
        self.assertEqual(result.returncode, 0, "Docker must remain available to establish cleanup.")
        self.assertNotIn(name, result.stdout.splitlines(), "Sandbox container remained after completion.")

    async def _wait_candidate_running(self, job_id: str, task: asyncio.Task):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            result = await asyncio.to_thread(_docker, "inspect", "--format", "{{.State.Running}}",
                                             container_name(job_id))
            if result.returncode == 0 and result.stdout.strip() == "true":
                # PID1 is an idle transfer helper. Wait for a file created only by
                # the sleeping candidate so this actually exercises active work.
                marker = await asyncio.to_thread(_docker, "exec", container_name(job_id),
                    "/usr/local/bin/python", "-I", "-S", "-B", "-c",
                    "import os; raise SystemExit(not os.path.isfile('/workspace/candidate-started'))")
                if marker.returncode == 0:
                    return
            if task.done():
                outcome = await task
                self.fail(f"Sandbox exited before the cancellation probe: {outcome.error_code}")
            await asyncio.sleep(0.05)
        self.fail("Sandbox did not reach a running state within the startup bound.")

    async def _python(self, source: str, limits: SandboxLimits | None = None):
        job_id = self._new_job()
        result = await self.runner.run("python", {"main.py": source}, ["python", "main.py"],
                                       limits or SandboxLimits(timeout_seconds=10),
                                       workspace=self.workspace, job_id=job_id)
        await self._assert_removed(job_id)
        return result


@unittest.skipUnless(PYTHON_READY, PYTHON_REASON)
class TestPythonSandboxDocker(_DockerCase):
    async def _checks(self, source, *, mode="tests", limits=None):
        job_id = self._new_job()
        result = await self.runner.run("python", {"test_measurement.py": source},
            ["python", "-m", "unittest", "discover"], limits or SandboxLimits(timeout_seconds=15),
            workspace=self.workspace, job_id=job_id, check_mode=mode)
        await self._assert_removed(job_id)
        return result

    async def test_measured_unittest_pass_and_failure_have_structured_counts(self):
        for assertion, expected in (("self.assertEqual(2 + 2, 4)", "pass"), ("self.assertEqual(2 + 2, 5)", "fail")):
            with self.subTest(status=expected):
                result = await self._checks("import unittest\nclass Measured(unittest.TestCase):\n    def test_value(self):\n        " + assertion + "\n")
                self.assertIsNone(result.error_code)
                self.assertEqual(result.checks["tests"]["status"], expected)
                self.assertEqual(result.checks["tests"]["total"], 1)
                self.assertEqual(result.exit_code, 0 if expected == "pass" else 1)

    async def test_empty_skipped_and_forged_python_output_never_pass(self):
        sources = {
            "empty": "# no tests defined\n",
            "skipped": "import unittest\n@unittest.skip('fixture')\nclass Measured(unittest.TestCase):\n    def test_skip(self):\n        pass\n",
            "forged": "import os\nprint('Ran 999 tests\\nOK')\nos.write(1, b'Ran 500 tests\\nOK\\n')\n",
        }
        for name, source in sources.items():
            with self.subTest(case=name):
                result = await self._checks(source)
                self.assertIsNone(result.error_code)
                self.assertEqual(result.checks["tests"]["status"], "inconclusive")
                self.assertEqual(result.checks["tests"]["passed"], 0)

    async def test_review_uses_pinned_ruff_and_ignores_noqa_suppression(self):
        source = "import unittest\nclass Measured(unittest.TestCase):\n    def test_pass(self):\n        self.assertTrue(True)\n"
        clean = await self._checks(source, mode="review")
        self.assertIsNone(clean.error_code)
        self.assertEqual(clean.checks["lint"], {"status": "pass", "tool": "ruff", "version": "0.17.6", "checked_files": 1, "exit_code": 0})
        ignored = await self._checks("import math  # noqa: F401\n" + source, mode="review")
        self.assertIsNone(ignored.error_code)
        self.assertEqual(ignored.checks["tests"]["status"], "pass")
        self.assertEqual(ignored.checks["lint"]["status"], "fail")

    async def test_check_helper_timeout_and_diagnostic_flood_cannot_emit_passing_records(self):
        cases = [("import time\ntime.sleep(30)\n", SandboxLimits(timeout_seconds=1), "timeout"),
                 ("print('x' * (1024 * 1024), flush=True)\n", SandboxLimits(timeout_seconds=10, max_output_bytes=1024), "output_limit")]
        for source, limits, error in cases:
            with self.subTest(error=error):
                result = await self._checks(source, limits=limits)
                self.assertEqual(result.error_code, error)
                self.assertIsNone(result.checks)

    async def test_network_has_only_loopback_and_external_connection_fails(self):
        result = await self._python("""import socket
interfaces = [name for _index, name in socket.if_nameindex()]
assert interfaces == ['lo'], interfaces
# Only attempt this unroutable documentation address after proving no external
# interface exists. This test never queries DNS or contacts a live web service.
with socket.socket() as connection:
    connection.settimeout(0.2)
    try:
        connection.connect(('192.0.2.1', 9))
    except OSError:
        print('network-blocked')
    else:
        raise AssertionError('External connection unexpectedly succeeded')
""")
        self.assertEqual(result.exit_code, 0)
        self.assertIn("network-blocked", result.stdout)

    async def test_ordinary_files_outside_workspace_cannot_be_written(self):
        result = await self._python("""from pathlib import Path
import os
assert os.getuid() != 0
for path in ('/etc/medha-escape-probe', '/opt/medha-escape-probe', '/tmp/medha-escape-probe', '/dev/shm/medha-escape-probe'):
    try:
        Path(path).write_text('escape')
    except OSError:
        pass
    else:
        raise AssertionError('Root filesystem was writable: ' + path)
Path('allowed.txt').write_text('workspace-only')
print('root-writes-blocked')
""")
        self.assertEqual(result.exit_code, 0)
        self.assertIn("root-writes-blocked", result.stdout)
        self.assertEqual(result.changed_files.get("allowed.txt"), "workspace-only")

    async def test_fork_stress_is_stopped_by_the_pid_limit(self):
        result = await self._python("""import errno, json, os, signal, time
children = []
blocked = False
try:
    # This is bounded at 64 children even if the configured PID cap regresses.
    for _ in range(64):
        try:
            pid = os.fork()
        except OSError as error:
            assert error.errno == errno.EAGAIN, error
            blocked = True
            break
        if pid == 0:
            time.sleep(4)
            os._exit(0)
        children.append(pid)
finally:
    for pid in children:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    for pid in children:
        os.waitpid(pid, 0)
assert blocked and len(children) < 16, (blocked, len(children))
print(json.dumps({'capped': blocked, 'children': len(children)}))
""", SandboxLimits(timeout_seconds=10, pids=16))
        self.assertEqual(result.exit_code, 0)
        result_data = json.loads(result.stdout)
        self.assertTrue(result_data["capped"])
        self.assertLess(result_data["children"], 16)

    async def test_memory_stress_is_killed_within_the_container_limit(self):
        result = await self._python("""# Bounded at 256 MiB even if the 64 MiB cgroup cap regresses.
chunks = [bytearray(1024 * 1024) for _ in range(256)]
print('allocation-unexpectedly-completed', len(chunks))
""", SandboxLimits(timeout_seconds=10, memory_mb=64))
        self.assertNotEqual(result.exit_code, 0)
        self.assertNotIn(result.error_code, {"sandbox_unavailable", "timeout", "output_limit", "cancelled"})
        self.assertTrue(result.exit_code in {137, -9} or result.resource_use.get("oom_killed") is True,
                        "A generic process error does not prove that the memory cap killed the workload.")
        self.assertNotIn("allocation-unexpectedly-completed", result.stdout)

    async def test_stdout_and_stderr_flooding_are_truncated(self):
        for stream in ("stdout", "stderr"):
            with self.subTest(stream=stream):
                result = await self._python(
                    f"import sys\nsys.{stream}.write('x' * (1024 * 1024))\nsys.{stream}.flush()\n",
                    SandboxLimits(timeout_seconds=10, max_output_bytes=4096),
                )
                self.assertLessEqual(len(result.stdout.encode()), 4096)
                self.assertLessEqual(len(result.stderr.encode()), 4096)
                self.assertTrue(getattr(result, stream + "_truncated"))
                self.assertNotEqual(result.exit_code, 0)
                self.assertEqual(result.error_code, "output_limit")

    async def test_timeout_removes_the_running_container(self):
        started = time.monotonic()
        result = await self._python("import time\nprint('candidate-started', flush=True)\ntime.sleep(30)\n",
                                    SandboxLimits(timeout_seconds=1))
        self.assertEqual(result.exit_code, 124)
        self.assertEqual(result.error_code, "timeout")
        self.assertIn("candidate-started", result.stdout)
        self.assertLess(time.monotonic() - started, 12, "Timeout and container removal exceeded the cleanup allowance.")

    async def test_cancellation_removes_the_running_container(self):
        job_id = self._new_job()
        cancel = asyncio.Event()
        task = asyncio.create_task(self.runner.run(
            "python", {"main.py": "from pathlib import Path\nimport time\nPath('candidate-started').write_text('ready')\ntime.sleep(30)\n"},
            ["python", "main.py"],
            SandboxLimits(timeout_seconds=30), workspace=self.workspace, job_id=job_id, cancel_event=cancel,
        ))
        try:
            await self._wait_candidate_running(job_id, task)
            started = time.monotonic()
            cancel.set()
            result = await asyncio.wait_for(task, timeout=10)
            self.assertEqual(result.exit_code, 130)
            self.assertEqual(result.error_code, "cancelled")
            self.assertLess(time.monotonic() - started, 10)
            await self._assert_removed(job_id)
        finally:
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass


@unittest.skipUnless(NODE_READY, NODE_REASON)
class TestNodeSandboxDocker(_DockerCase):
    language = "node"

    async def _checks(self, source, *, mode="tests"):
        job_id = self._new_job()
        result = await self.runner.run("node", {"measurement.test.cjs": source}, ["node", "--test", "measurement.test.cjs"],
            SandboxLimits(timeout_seconds=15), workspace=self.workspace, job_id=job_id, check_mode=mode)
        await self._assert_removed(job_id)
        return result

    async def test_node_declared_tests_have_structured_pass_and_failure_counts(self):
        for condition, expected in (("true", "pass"), ("false", "fail")):
            with self.subTest(status=expected):
                result = await self._checks("const test=require('node:test');const assert=require('node:assert/strict');\ntest('measured',()=>assert.ok(" + condition + "));\n")
                self.assertIsNone(result.error_code)
                self.assertEqual(result.checks["tests"]["status"], expected)
                self.assertEqual(result.checks["tests"]["total"], 1)

    async def test_node_empty_skipped_and_forged_tap_output_never_pass(self):
        sources = {"empty": "// no declared tests\n",
                   "skipped": "require('node:test').skip('fixture',()=>{});\n",
                   "forged": "console.log('TAP version 13\\n1..999\\n# pass 999');\n"}
        for name, source in sources.items():
            with self.subTest(case=name):
                result = await self._checks(source)
                self.assertIsNone(result.error_code)
                self.assertEqual(result.checks["tests"]["status"], "inconclusive")
                self.assertEqual(result.checks["tests"]["passed"], 0)

    async def test_node_review_reports_syntax_evidence_and_full_lint_inconclusive(self):
        result = await self._checks("require('node:test')('fixture',()=>{});\n", mode="review")
        self.assertIsNone(result.error_code)
        self.assertEqual(result.checks["tests"]["status"], "pass")
        self.assertEqual(result.checks["lint"]["tool"], "node_check")
        self.assertEqual(result.checks["lint"]["exit_code"], 0)
        self.assertEqual(result.checks["lint"]["status"], "inconclusive")

    async def test_node_runs_standard_library_code_and_returns_workspace_changes(self):
        job_id = self._new_job()
        result = await self.runner.run("node", {"main.js": """const fs = require('node:fs');
const os = require('node:os');
if (process.getuid() === 0) throw new Error('Candidate must be non-root');
if (Object.keys(os.networkInterfaces()).some(name => name !== 'lo')) throw new Error('External network interface');
fs.writeFileSync('result.json', JSON.stringify({sum: 2 + 3}));
console.log('node-complete');
"""}, ["node", "main.js"], SandboxLimits(timeout_seconds=10), workspace=self.workspace, job_id=job_id)
        self.assertEqual(result.exit_code, 0)
        self.assertIn("node-complete", result.stdout)
        self.assertEqual(json.loads(result.changed_files["result.json"]), {"sum": 5})
        await self._assert_removed(job_id)
