"""Offline tests for the authenticated beta load runner."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError

from scripts.loadtest import ChatClient, load_users, safe_target


class LoadTestHelperTests(unittest.TestCase):
    def test_users_file_requires_distinct_accounts_without_echoing_secrets(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "users.json"
            path.write_text(json.dumps([
                {"email": "one@example.test", "password": "secret-one"},
                {"email": "two@example.test", "password": "secret-two"},
            ]), encoding="utf-8")
            users = load_users(path, 2)
            self.assertEqual([user.email for user in users], ["one@example.test", "two@example.test"])
            path.write_text(json.dumps([
                {"email": "same@example.test", "password": "secret-one"},
                {"email": "SAME@example.test", "password": "secret-two"},
            ]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "distinct") as raised:
                load_users(path, 2)
            self.assertNotIn("secret-one", str(raised.exception))

    def test_report_target_removes_userinfo_query_and_fragment(self):
        self.assertEqual(
            safe_target("https://operator:token@beta.example/path?key=private#section"),
            "https://beta.example/path",
        )

    def test_http_error_body_and_reason_are_not_in_measurement(self):
        private_text = "password=do-not-print"

        class FakeOpener:
            def open(self, request, timeout):
                del request, timeout
                raise HTTPError(None, 403, private_text, {}, io.BytesIO(private_text.encode()))

        sample = ChatClient("https://example.test", FakeOpener()).chat("test")
        self.assertEqual(sample.status, "http_403")
        self.assertNotIn(private_text, sample.status)


if __name__ == "__main__":
    unittest.main()
