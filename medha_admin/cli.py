"""Manage beta accounts, feedback, invitations, and runtime flags locally."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import TextIO

from backend.config import Settings
from backend.database import BOOLEAN_RUNTIME_FLAGS, RUNTIME_FLAGS, Database
from backend.user_data import UploadStore
from backend.workspaces import WorkspaceRepository


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return number


def _parser(settings: Settings) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Path(settings.database_path))
    parser.add_argument("--uploads-dir", type=Path, default=Path(settings.upload_storage_dir))
    groups = parser.add_subparsers(dest="group", required=True)

    users = groups.add_parser("users", help="list and manage accounts")
    user_actions = users.add_subparsers(dest="action", required=True)
    user_actions.add_parser("list", help="list account IDs and status")
    for action in ("disable", "enable", "delete"):
        command = user_actions.add_parser(action)
        command.add_argument("user_id")
    role = user_actions.add_parser("role", help="set a user's role")
    role.add_argument("user_id")
    role.add_argument("role", choices=("user", "admin"))

    feedback = groups.add_parser("feedback", help="review user-submitted feedback")
    feedback.add_argument("--limit", type=_positive_int, default=100)

    flags = groups.add_parser("flags", help="show or change persistent runtime flags")
    flag_actions = flags.add_subparsers(dest="action", required=True)
    flag_actions.add_parser("list")
    set_flag = flag_actions.add_parser("set")
    set_flag.add_argument("name", choices=sorted(RUNTIME_FLAGS))
    set_flag.add_argument("value")

    workspace = groups.add_parser("workspace", help="provision a private workspace for an existing owner")
    workspace.add_argument("kind", choices=("laboratory", "enterprise"))
    workspace.add_argument("--name", required=True)
    workspace.add_argument("--owner-id", required=True)
    workspace.add_argument("--seats", type=_positive_int, required=True)

    groups.add_parser("metrics", help="show aggregate counts only")
    return parser


def _json(data: object, output: TextIO) -> None:
    print(json.dumps(data, ensure_ascii=False, sort_keys=True, default=str), file=output)


def _run(args: argparse.Namespace, settings: Settings, database: Database, uploads: UploadStore, output: TextIO) -> None:
    if args.group == "users":
        if args.action == "list":
            with database.connection() as connection:
                rows = connection.execute(
                    "SELECT id, email, role, disabled, created_at FROM users ORDER BY created_at, id"
                ).fetchall()
            _json([dict(row) for row in rows], output)
            return

        with database.connection() as connection:
            existing = connection.execute("SELECT id FROM users WHERE id=?", (args.user_id,)).fetchone()
        if existing is None:
            raise ValueError("User was not found.")
        if args.action == "delete":
            # Remove files while metadata is intact; a filesystem failure leaves the account retryable.
            uploads.delete_user_files(args.user_id)
            with database.transaction() as connection:
                connection.execute("DELETE FROM users WHERE id=?", (args.user_id,))
            _json({"ok": True, "user_id": args.user_id, "deleted": True}, output)
        elif args.action in {"disable", "enable"}:
            disabled = args.action == "disable"
            with database.transaction() as connection:
                connection.execute("UPDATE users SET disabled=? WHERE id=?", (int(disabled), args.user_id))
                if disabled:
                    # Re-enabling never revives old browser tokens.
                    connection.execute(
                        "UPDATE sessions SET revoked_at=COALESCE(revoked_at, ?) WHERE user_id=?",
                        (time.time(), args.user_id),
                    )
            _json({"ok": True, "user_id": args.user_id, "disabled": disabled}, output)
        else:
            with database.transaction() as connection:
                connection.execute("UPDATE users SET role=? WHERE id=?", (args.role, args.user_id))
            _json({"ok": True, "user_id": args.user_id, "role": args.role}, output)
        return

    if args.group == "feedback":
        with database.connection() as connection:
            rows = connection.execute(
                "SELECT f.id, f.message_id, f.rating, f.comment, f.created_at, u.email "
                "FROM feedback f JOIN users u ON u.id=f.user_id "
                "ORDER BY f.created_at DESC LIMIT ?", (args.limit,),
            ).fetchall()
        _json([dict(row) for row in rows], output)
        return

    if args.group == "flags":
        defaults: dict[str, bool | int] = {
            "maintenance": settings.maintenance,
            "read_only": settings.read_only,
            "signups_enabled": settings.signups_enabled,
            "max_users": settings.max_users,
        }
        if args.action == "list":
            _json({name: database.get_runtime_flag(name, defaults[name]) for name in sorted(RUNTIME_FLAGS)}, output)
            return
        if args.name in BOOLEAN_RUNTIME_FLAGS:
            normalized = args.value.lower()
            if normalized not in {"true", "false"}:
                raise ValueError("Boolean flags must be set to true or false.")
            value: bool | int = normalized == "true"
        else:
            try:
                value = _positive_int(args.value)
            except (ValueError, argparse.ArgumentTypeError) as exc:
                raise ValueError("max_users must be a positive integer.") from exc
        database.set_runtime_flag(args.name, value)
        _json({"ok": True, "name": args.name, "value": value}, output)
        return

    if args.group == "workspace":
        workspace_id = WorkspaceRepository(database).provision(args.kind, args.name, args.owner_id, args.seats)
        _json({"workspace_id": workspace_id}, output)
        return

    if args.group == "metrics":
        _json(database.counters(), output)
        return
    raise ValueError("Unknown admin command.")


def main(
    argv: list[str] | None = None,
    *,
    database: Database | None = None,
    uploads: UploadStore | None = None,
    output: TextIO | None = None,
) -> int:
    settings = Settings.from_env()
    args = _parser(settings).parse_args(argv)
    selected_database = database or Database(args.database)
    selected_database.initialize()
    selected_uploads = uploads or UploadStore(
        selected_database, args.uploads_dir, settings.max_upload_bytes, settings.user_upload_quota_bytes
    )
    try:
        _run(args, settings, selected_database, selected_uploads, output or sys.stdout)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
