"""Execute the reviewed reproduction fixture only in the pinned Docker sandbox.

The deterministic worker tests fake execution measurements explicitly. These
additional gates establish that the actual fixed checks and reference program
work together, and reject an original-data-only implementation, on a Docker host.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from app.reproduction.contracts import TEST_COMMAND, validate_result
from app.sandbox.runner import SandboxLimits

from .test_reproduction_contracts import example_contract, valid_result
from .test_sandbox_docker import PYTHON_READY, PYTHON_REASON, _DockerCase


@unittest.skipUnless(PYTHON_READY, PYTHON_REASON)
class TestReproductionDocker(_DockerCase):
    async def _execute(self, contract, source):
        files = {**contract["seed_files"], "analysis.py": source}
        job = self._new_job()
        result = await self.runner.run("python", files, ["python", "analysis.py"],
            SandboxLimits(timeout_seconds=15), workspace=self.workspace, job_id=job)
        await self._assert_removed(job)
        self.assertIsNone(result.error_code)
        self.assertEqual(result.exit_code, 0, result.stderr)
        self.assertIn("result.json", result.changed_files)
        validate_result(contract, result.changed_files["result.json"])
        return {**files, **result.changed_files}

    async def _review(self, files):
        job = self._new_job()
        result = await self.runner.run("python", files, TEST_COMMAND,
            SandboxLimits(timeout_seconds=30), workspace=self.workspace, job_id=job, check_mode="review")
        await self._assert_removed(job)
        self.assertIsNone(result.error_code)
        self.assertFalse(result.stdout_truncated or result.stderr_truncated)
        self.assertEqual(result.changed_files, {}, "Fixed checks must leave the approved workspace unchanged.")
        self.assertEqual(result.deleted_files, [])
        return result

    async def _passing(self, method, csv_text=None):
        contract = example_contract(method, csv_text)
        source = (Path(__file__).parent / "fixtures" / "reproduction_analysis.py").read_text()
        files = await self._execute(contract, source)
        result = await self._review(files)
        self.assertEqual(result.exit_code, 0, result.stderr)
        self.assertEqual(result.checks["tests"]["status"], "pass")
        self.assertEqual(result.checks["tests"]["passed"], 3)
        self.assertEqual(result.checks["tests"]["skipped"], 0)
        self.assertEqual(result.checks["lint"]["status"], "pass")

    async def test_summary_and_changed_dataset_checks_pass(self):
        await self._passing("csv_summary")

    async def test_regression_and_changed_dataset_checks_pass(self):
        await self._passing("linear_regression")

    async def test_bom_blank_rows_and_missing_measurements_follow_the_reviewed_parser(self):
        await self._passing("linear_regression", "\ufeff x , y \r\n1,3\r\n,5\r\n , \r\n2,5\r\n3,7\r\n4,9\r\n")

    async def test_hardcoded_original_result_fails_changed_dataset_checks(self):
        contract = example_contract("linear_regression")
        encoded = json.dumps(valid_result(contract), ensure_ascii=True, allow_nan=False)
        source = ("from pathlib import Path\n\n"
                  f"Path('result.json').write_text({encoded!r}, encoding='utf-8')\n")
        files = await self._execute(contract, source)
        result = await self._review(files)
        self.assertNotEqual(result.exit_code, 0)
        self.assertEqual(result.checks["tests"]["status"], "fail")
        self.assertEqual(result.checks["tests"]["total"], 3)
        self.assertGreaterEqual(result.checks["tests"]["failed"], 2)
