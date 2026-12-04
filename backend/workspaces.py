"""Private workspace membership is independent of a user's personal plan."""

from __future__ import annotations

import secrets
import sqlite3
import time
import uuid

from backend.database import Database, token_digest


class WorkspaceAccessError(ValueError):
    pass


class WorkspaceRepository:
    def __init__(self, database: Database) -> None:
        self.database = database

    def provision(self, kind: str, name: str, owner_id: str, seats: int) -> str:
        minimum = {"enterprise": 5, "laboratory": 10}.get(kind)
        if minimum is None or seats < minimum or not 1 <= len(name.strip()) <= 100:
            raise ValueError(
                "Provide a workspace name and at least 5 enterprise or 10 laboratory seats."
            )
        workspace_id = str(uuid.uuid4())
        with self.database.transaction() as db:
            if not db.execute(
                "SELECT 1 FROM users WHERE id=? AND disabled=0", (owner_id,)
            ).fetchone():
                raise ValueError("Choose an active account as the workspace owner.")
            db.execute(
                "INSERT INTO workspaces(id,name,kind,seat_limit) VALUES (?,?,?,?)",
                (workspace_id, name.strip(), kind, seats),
            )
            db.execute(
                "INSERT INTO workspace_members VALUES (?,?,'owner')",
                (workspace_id, owner_id),
            )
        return workspace_id

    def memberships(self, user_id: str) -> list[dict]:
        with self.database.connection() as db:
            rows = db.execute(
                "SELECT w.id,w.name,w.kind,m.role FROM workspaces w JOIN workspace_members m "
                "ON w.id=m.workspace_id WHERE m.user_id=? ORDER BY w.name,w.id",
                (user_id,),
            )
            return [dict(row) for row in rows]

    @staticmethod
    def _owner(db: sqlite3.Connection, workspace_id: str, user_id: str) -> None:
        if not db.execute(
            "SELECT 1 FROM workspace_members WHERE workspace_id=? AND user_id=? AND role='owner'",
            (workspace_id, user_id),
        ).fetchone():
            raise WorkspaceAccessError("Workspace owner access required.")

    def invite(self, workspace_id: str, owner_id: str, email: str) -> str:
        recipient = email.strip().lower()
        now = time.time()
        token = secrets.token_urlsafe(32)
        with self.database.transaction() as db:
            self._owner(db, workspace_id, owner_id)
            member = db.execute(
                "SELECT 1 FROM workspace_members m JOIN users u ON u.id=m.user_id "
                "WHERE m.workspace_id=? AND u.email=?",
                (workspace_id, recipient),
            ).fetchone()
            if member:
                raise ValueError("This account already belongs to the workspace.")
            # Reissuing rotates the previous token. Expired invites no longer reserve a seat.
            db.execute(
                "DELETE FROM workspace_invitations WHERE workspace_id=? AND (expires_at<=? OR email=?)",
                (workspace_id, now, recipient),
            )
            available = db.execute(
                "SELECT seat_limit - (SELECT COUNT(*) FROM workspace_members WHERE workspace_id=w.id) "
                "- (SELECT COUNT(*) FROM workspace_invitations WHERE workspace_id=w.id) FROM workspaces w WHERE id=?",
                (workspace_id,),
            ).fetchone()[0]
            if available <= 0:
                raise ValueError("All workspace seats are assigned or reserved.")
            db.execute(
                "INSERT INTO workspace_invitations(token_hash,workspace_id,email,issued_by,expires_at) VALUES (?,?,?,?,?)",
                (
                    token_digest(token),
                    workspace_id,
                    recipient,
                    owner_id,
                    now + 7 * 86400,
                ),
            )
        return token

    def revoke(self, workspace_id: str, owner_id: str, email: str) -> None:
        with self.database.transaction() as db:
            self._owner(db, workspace_id, owner_id)
            db.execute(
                "DELETE FROM workspace_invitations WHERE workspace_id=? AND email=?",
                (workspace_id, email.strip().lower()),
            )

    def join(self, user_id: str, token: str) -> dict:
        digest = token_digest(token)
        with self.database.transaction() as db:
            row = db.execute(
                "SELECT w.id,w.name,w.kind FROM workspace_invitations i JOIN workspaces w ON w.id=i.workspace_id "
                "JOIN users u ON u.email=i.email WHERE u.id=? AND u.disabled=0 AND i.token_hash=? AND i.expires_at>?",
                (user_id, digest, time.time()),
            ).fetchone()
            if row is None:
                raise ValueError(
                    "This invitation is invalid or unavailable for this account."
                )
            # One transaction converts a reserved seat into a membership and consumes the secret.
            db.execute(
                "INSERT INTO workspace_members VALUES (?,?,'member')",
                (row["id"], user_id),
            )
            db.execute(
                "DELETE FROM workspace_invitations WHERE token_hash=?", (digest,)
            )
            return {**dict(row), "role": "member"}
