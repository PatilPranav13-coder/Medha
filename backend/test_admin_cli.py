from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from backend.auth import AuthError, AuthRepository
from backend.database import Database, token_digest
from backend.user_data import UploadStore
from medha_admin.cli import main


class AdminCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.database = Database(root / "medha.sqlite3")
        self.database.initialize()
        self.auth = AuthRepository(self.database, max_users=10, session_ttl_seconds=3600)
        self.auth.initialize("first-invite")
        self.user, self.session_token, _ = self.auth.signup(
            "learner@example.edu", "a sufficiently long password", "first-invite", "consent-v1"
        )
        self.store = UploadStore(self.database, root / "uploads", max_file_bytes=2048, quota_bytes=4096)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def run_cli(self, *arguments: str) -> tuple[int, str]:
        output = io.StringIO()
        result = main(list(arguments), database=self.database, uploads=self.store, output=output)
        return result, output.getvalue()

    def test_account_list_disable_revoke_enable_and_role_commands(self) -> None:
        status, payload = self.run_cli("users", "list")
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(payload)[0]["id"], self.user["id"])
        self.assertNotIn("password_hash", payload)

        status, payload = self.run_cli("users", "disable", self.user["id"])
        self.assertEqual(status, 0)
        self.assertTrue(json.loads(payload)["disabled"])
        self.assertIsNone(self.auth.find_session(self.session_token))
        with self.assertRaises(AuthError):
            self.auth.login("learner@example.edu", "a sufficiently long password")
        status, payload = self.run_cli("users", "enable", self.user["id"])
        self.assertEqual(status, 0)
        self.assertFalse(json.loads(payload)["disabled"])
        # Enabling the account must not revive the token revoked during disable.
        self.assertIsNone(self.auth.find_session(self.session_token))
        _, fresh_token, _ = self.auth.login("learner@example.edu", "a sufficiently long password")
        self.assertIsNotNone(self.auth.find_session(fresh_token))

    def test_role_and_flag_commands_are_allowlisted_and_validated(self) -> None:
        status, payload = self.run_cli("users", "role", self.user["id"], "admin")
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(payload)["role"], "admin")
        status, payload = self.run_cli("flags", "set", "maintenance", "true")
        self.assertEqual(status, 0)
        self.assertTrue(self.database.get_runtime_flag("maintenance", False))
        status, payload = self.run_cli("flags", "list")
        self.assertTrue(json.loads(payload)["maintenance"])
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            status = main(["flags", "set", "maintenance", "yes"], database=self.database, uploads=self.store, output=io.StringIO())
        self.assertEqual(status, 2)
        self.assertIn("true or false", stderr.getvalue())

    def test_invites_are_random_stored_as_hashes_and_can_expire(self) -> None:
        status, payload = self.run_cli("invite", "--max-uses", "2", "--expires-in-days", "3")
        self.assertEqual(status, 0)
        invitation = json.loads(payload)
        self.assertEqual(invitation["max_uses"], 2)
        self.assertEqual(len(invitation["invite_code"]), 32)
        with self.database.connection() as connection:
            row = connection.execute("SELECT code_hash, max_uses, expires_at FROM invite_codes WHERE code_hash=?", (token_digest(invitation["invite_code"]),)).fetchone()
        self.assertIsNotNone(row)
        self.assertNotEqual(row["code_hash"], invitation["invite_code"])
        self.assertEqual(row["max_uses"], 2)
        self.assertGreater(row["expires_at"], 0)

    def test_feedback_command_shows_feedback_and_metrics_stay_counts_only(self) -> None:
        with self.database.transaction() as connection:
            connection.execute(
                "INSERT INTO conversations(id,user_id,title,created_at,updated_at) VALUES ('conversation-a',?,'Test',1,1)",
                (self.user["id"],),
            )
        from backend.chat_repository import ChatRepository

        message_id = ChatRepository(self.database).append_message(
            self.user["id"], "conversation-a", "assistant", "An answer"
        )
        ChatRepository(self.database).add_feedback(
            self.user["id"], message_id, -1, "The citation is missing."
        )
        status, payload = self.run_cli("feedback")
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(payload)[0]["comment"], "The citation is missing.")
        status, payload = self.run_cli("metrics")
        metrics = json.loads(payload)
        self.assertEqual(status, 0)
        self.assertEqual(metrics["feedback"], 1)
        self.assertNotIn("citation", payload)

    def test_delete_removes_account_files_and_database_rows(self) -> None:
        self.store.add(self.user["id"], "private.txt", b"A private engineering note for this account.")
        stored_path = next(self.store.storage_dir.iterdir())
        status, payload = self.run_cli("users", "delete", self.user["id"])
        self.assertEqual(status, 0)
        self.assertTrue(json.loads(payload)["deleted"])
        self.assertFalse(stored_path.exists())
        self.assertIsNone(self.auth.find_session(self.session_token))
        with self.database.connection() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM users WHERE id=?", (self.user["id"],)).fetchone()[0], 0)
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM upload_chunks").fetchone()[0], 0)

    def test_unknown_account_does_not_change_anything(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            status = main(["users", "delete", "missing-user"], database=self.database, uploads=self.store, output=io.StringIO())
        self.assertEqual(status, 2)
        self.assertIn("not found", stderr.getvalue())
        self.assertIsNotNone(self.auth.find_session(self.session_token))


if __name__ == "__main__":
    unittest.main()
