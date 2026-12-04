from __future__ import annotations

import shutil
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from backend.auth import AuthRepository, hash_password
from backend.database import MIGRATIONS, Database, token_digest
from backend.workspaces import WorkspaceAccessError, WorkspaceRepository


class WorkspaceInvitationTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.database = Database(self.root / "accounts.sqlite3")
        self.database.initialize()
        auth = AuthRepository(self.database, max_users=3, session_ttl_seconds=3600)
        self.owner, _, _ = auth.signup("owner@example.org", "a long password", "v1")
        self.member, _, _ = auth.signup("member@example.org", "a long password", "v1")
        self.repo = WorkspaceRepository(self.database)
        self.workspace = self.repo.provision(
            "enterprise", "Enterprise", self.owner["id"], 5
        )

    def issue(self, email: str) -> str:
        return self.repo.invite(self.workspace, self.owner["id"], email)

    def test_rotated_revoked_and_expired_invitations_cannot_be_redeemed(self) -> None:
        email = self.member["email"]
        old = self.issue(email)
        current = self.issue(email.upper())
        with self.database.connection() as db:
            row = db.execute("SELECT * FROM workspace_invitations").fetchone()
            self.assertEqual(row["token_hash"], token_digest(current))
            self.assertNotIn(current, tuple(row))
        with self.assertRaises(ValueError):
            self.repo.join(self.member["id"], old)
        self.repo.revoke(self.workspace, self.owner["id"], email)
        with self.assertRaises(ValueError):
            self.repo.join(self.member["id"], current)
        with patch("backend.workspaces.time.time", return_value=1000):
            expired = self.issue(email)
        with self.assertRaises(ValueError):
            self.repo.join(self.member["id"], expired)
        current = self.issue(email)
        result = self.repo.join(self.member["id"], current)
        self.assertEqual(result["kind"], "enterprise")
        with self.assertRaisesRegex(ValueError, "already belongs"):
            self.issue(email)

    def test_concurrent_invitations_cannot_overbook_the_last_seat(self) -> None:
        for index in range(3):
            self.issue(f"reserved{index}@example.org")

        def reserve(email: str) -> bool:
            try:
                self.issue(email)
            except ValueError as exc:
                self.assertIn("seats", str(exc))
                return False
            return True

        with ThreadPoolExecutor(max_workers=3) as workers:
            outcomes = list(
                workers.map(reserve, (f"next{i}@example.org" for i in range(3)))
            )
        self.assertEqual(outcomes.count(True), 1)
        self.repo.revoke(self.workspace, self.owner["id"], "reserved1@example.org")
        self.assertTrue(self.issue("last@example.org"))

    def test_cross_workspace_revoke_and_account_recreation(self) -> None:
        token = self.issue(self.member["email"])
        other = self.repo.provision("laboratory", "Other", self.member["id"], 10)
        with self.assertRaises(WorkspaceAccessError):
            self.repo.revoke(self.workspace, self.member["id"], self.member["email"])
        self.repo.revoke(other, self.member["id"], self.member["email"])
        with self.database.transaction() as db:
            db.execute("DELETE FROM users WHERE id=?", (self.member["id"],))
        auth = AuthRepository(self.database, max_users=3, session_ttl_seconds=3600)
        replacement, _, _ = auth.signup(
            self.member["email"], "a new long password", "v1"
        )
        with self.assertRaises(ValueError):
            self.repo.join(replacement["id"], token)

    def test_upgrade_preserves_login_and_never_converts_global_signup_codes(
        self,
    ) -> None:
        migrations = self.root / "previous"
        migrations.mkdir()
        for path in sorted(MIGRATIONS.glob("*.sql")):
            if int(path.name.split("_")[0]) < 5:
                shutil.copyfile(path, migrations / path.name)
        database = Database(self.root / "previous.sqlite3", migrations)
        database.initialize()
        salt, digest = hash_password("pre-existing password")
        with database.transaction() as db:
            db.execute(
                "INSERT INTO users(id,email,password_salt,password_hash) VALUES (?,?,?,?)",
                ("existing", "existing@example.org", salt, digest),
            )
            db.execute(
                "INSERT INTO invite_codes(code_hash,max_uses) VALUES (?,5)",
                (token_digest("old-code"),),
            )
        upgraded = Database(database.path)
        upgraded.initialize()
        auth = AuthRepository(upgraded, max_users=3, session_ttl_seconds=3600)
        account, _, _ = auth.login("existing@example.org", "pre-existing password")
        self.assertEqual(account["plan"], "free")
        repo = WorkspaceRepository(upgraded)
        self.assertEqual(repo.memberships(account["id"]), [])
        with self.assertRaises(ValueError):
            repo.join(account["id"], "old-code")
