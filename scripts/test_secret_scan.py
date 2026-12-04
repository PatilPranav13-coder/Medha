"""Offline tests for current-tree and Git-history secret scanning."""
from __future__ import annotations

import io
import unittest
from unittest.mock import patch

from scripts.secret_scan import scan_history


class SecretHistoryScanTests(unittest.TestCase):
    def test_history_matches_are_counted_without_returning_the_secret(self):
        secret = b"github_pat_" + b"a" * 32

        class FakeProcess:
            stdout = io.BytesIO(b"+example = '" + secret + b"'\n")

            def wait(self):
                return 0

        with patch("scripts.secret_scan.subprocess.Popen", return_value=FakeProcess()):
            self.assertEqual(scan_history(), 1)

    def test_git_failure_is_reported_as_a_safe_error(self):
        class FakeProcess:
            stdout = io.BytesIO(b"")

            def wait(self):
                return 1

        with patch("scripts.secret_scan.subprocess.Popen", return_value=FakeProcess()):
            with self.assertRaisesRegex(RuntimeError, "Could not scan Git history"):
                scan_history()


if __name__ == "__main__":
    unittest.main()
