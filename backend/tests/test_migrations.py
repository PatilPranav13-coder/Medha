"""Offline migrations against both empty and actual pre-consolidation schemas.

The SQL fixture is a frozen schema from medha-2.0, rather than today's ORM
metadata. This catches missing upgrade steps that create_all-based tests miss.
"""
from __future__ import annotations

import os
import runpy
from pathlib import Path
import sqlite3
import subprocess
import sys

from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.schema import CreateTable

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "backend" / "alembic.ini"
FIXTURE = Path(__file__).parent / "fixtures" / "medha_2_0_schema.sql"
HEAD = ScriptDirectory.from_config(Config(str(CONFIG))).get_current_head()


def migrate(database: Path, *command: str) -> None:
    environment = {**os.environ, "MEDHA_DATABASE_URL": f"sqlite:///{database.as_posix()}",
                   "MEDHA_AUTH_SECRET": "migration-fixture-only-unique-long-secret"}
    result = subprocess.run([sys.executable, "-m", "alembic", "-c", str(CONFIG), *command],
        cwd=ROOT, env=environment, capture_output=True, text=True, timeout=45, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def columns(connection: sqlite3.Connection, table: str) -> set[str]:
    # Called only with literal, test-owned table names.
    return {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}


INITIAL_COLUMNS = {
    "users": {"id", "email", "password_hash", "created_at"},
    "projects": {"id", "user_id", "name", "description", "instructions", "created_at", "updated_at"},
    "conversations": {"id", "user_id", "project_id", "title", "mode", "model_name", "created_at", "updated_at"},
    "messages": {"id", "conversation_id", "role", "content", "model_name", "input_tokens", "output_tokens", "sources", "created_at"},
    "documents": {"id", "user_id", "project_id", "filename", "extension", "size_bytes", "extracted_text", "created_at"},
    "document_chunks": {"id", "document_id", "user_id", "project_id", "chunk_index", "content", "embedding"},
    "memories": {"id", "user_id", "project_id", "label", "content", "created_at"},
    "artifacts": {"id", "user_id", "project_id", "conversation_id", "name", "kind", "content", "created_at"},
}


def assert_initial_schema(connection: sqlite3.Connection) -> None:
    tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert tables == {*INITIAL_COLUMNS, "alembic_version"}
    for table, expected in INITIAL_COLUMNS.items():
        assert columns(connection, table) == expected


def test_initial_revision_is_frozen_and_can_upgrade(tmp_path):
    database = tmp_path / "initial.db"
    migrate(database, "upgrade", "0001_initial")
    with sqlite3.connect(database) as connection:
        assert_initial_schema(connection)
    migrate(database, "upgrade", "head")
    with sqlite3.connect(database) as connection:
        assert "active_generation_id" in columns(connection, "conversations")
    migrate(database, "downgrade", "0001_initial")
    with sqlite3.connect(database) as connection:
        assert_initial_schema(connection)
    migrate(database, "downgrade", "base")
    with sqlite3.connect(database) as connection:
        assert {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")} == {"alembic_version"}


def test_initial_embedding_schema_is_fixed_across_database_dialects(monkeypatch):
    # A future setting or ORM edit must not rewrite a historical migration.
    monkeypatch.setenv("MEDHA_EMBEDDING_DIMENSION", "1536")
    revision = runpy.run_path(str(ROOT / "backend" / "alembic" / "versions" / "0001_initial.py"))
    table = revision["metadata"].tables["document_chunks"]
    assert "embedding VECTOR(768)" in str(CreateTable(table).compile(dialect=postgresql.dialect()))
    assert "embedding JSON" in str(CreateTable(table).compile(dialect=sqlite.dialect()))


def test_fresh_migration_round_trip(tmp_path):
    database = tmp_path / "fresh.db"
    migrate(database, "upgrade", "head")
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT version_num FROM alembic_version").fetchone()[0] == HEAD
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"conversation_summaries", "message_attachments"} <= tables
        assert "ix_messages_conversation_order" in {r[1] for r in connection.execute("PRAGMA index_list(messages)")}
        assert {"conversation_id", "enabled", "since", "pairs", "updated_at"} == columns(connection, "conversation_summaries")
        assert {"message_id", "source_number", "chunk_id", "sha256"} == columns(connection, "message_attachments")
        assert {"project_plugins", "research_runs", "account_sessions", "audit_events", "saved_papers", "saved_searches"} <= tables
        assert {"producer", "library_key", "storage_key", "sha256", "source_url", "license_label", "retrieved_at"} <= columns(connection, "documents")
        assert {"model_provider", "model_version", "latency_ms", "summary_used", "memory_count"} <= columns(connection, "messages")
        assert "active_generation_id" in columns(connection, "conversations")
    migrate(database, "downgrade", "0001_initial")
    with sqlite3.connect(database) as connection:
        assert "ix_messages_conversation_order" not in {r[1] for r in connection.execute("PRAGMA index_list(messages)")}
        assert not columns(connection, "conversation_summaries") and not columns(connection, "message_attachments")
        assert "storage_key" not in columns(connection, "documents")
        assert "page_number" not in columns(connection, "document_chunks")
        assert "model_provider" not in columns(connection, "messages")
        assert "active_generation_id" not in columns(connection, "conversations")
    migrate(database, "upgrade", "head")
    migrate(database, "current", "--check-head")
    with sqlite3.connect(database) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []


def test_upgrade_existing_medha_2_database_preserves_evidence_and_messages(tmp_path):
    database = tmp_path / "existing.db"
    with sqlite3.connect(database) as connection:
        connection.executescript(FIXTURE.read_text(encoding="utf-8"))
        connection.execute("INSERT INTO users(id,email,password_hash,created_at) VALUES(?,?,?,?)",
                           ("user", "fixture@example.invalid", "unusable-test-hash", "2026-01-01"))
        connection.execute("INSERT INTO projects(id,user_id,name,description,instructions,created_at,updated_at) VALUES(?,?,?,?,?,?,?)",
                           ("project", "user", "Existing research", "", "", "2026-01-01", "2026-01-01"))
        connection.execute("INSERT INTO documents(id,user_id,project_id,filename,extension,size_bytes,extracted_text,created_at) VALUES(?,?,?,?,?,?,?,?)",
                           ("document", "user", "project", "prior.txt", ".txt", 15, "Preserve this.", "2026-01-01"))
        connection.execute("INSERT INTO document_chunks(id,document_id,user_id,project_id,chunk_index,page_number,content,embedding) VALUES(?,?,?,?,?,?,?,?)",
                           ("passage", "document", "user", "project", 0, 7, "Preserve this.", None))
        connection.execute("INSERT INTO conversations(id,user_id,project_id,title,mode,model_name,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)",
                           ("conversation", "user", "project", "Prior work", "research", "baseline", "2026-01-01", "2026-01-01"))
        connection.execute("INSERT INTO messages(id,conversation_id,role,content,model_name,input_tokens,output_tokens,sources,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
                           ("message", "conversation", "assistant", "Existing answer", "baseline", 10, 4, "[]", "2026-01-01"))
        connection.commit()
    migrate(database, "upgrade", "head")
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT version_num FROM alembic_version").fetchone()[0] == HEAD
        assert connection.execute("SELECT display_name,response_preferences,share_new_messages,billing_customer_id,billing_checkout_id FROM users").fetchone() == ("", "", 0, None, None)
        assert connection.execute("SELECT count(*) FROM chat_pool_candidates").fetchone() == (0,)
        assert connection.execute("SELECT filename,extracted_text,storage_key,sha256,source_url,license_label FROM documents").fetchone() == (
            "prior.txt", "Preserve this.", None, None, "", "")
        assert connection.execute("SELECT plan,consent_version,consent_at FROM users WHERE id='user'").fetchone() == ("free", None, None)
        assert connection.execute("SELECT failed_login_count,login_locked_until FROM users WHERE id='user'").fetchone() == (0, 0)
        assert connection.execute("SELECT COUNT(*) FROM workspace_members").fetchone() == (0,)
        assert connection.execute("SELECT content,page_number,embedding_model FROM document_chunks").fetchone() == (
            "Preserve this.", 7, None)
        assert connection.execute("SELECT active_generation_id FROM conversations").fetchone() == (None,)
        assert connection.execute("SELECT content,input_tokens,output_tokens,model_provider,model_version,latency_ms FROM messages").fetchone() == (
            "Existing answer", 10, 4, "", "", None)
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []


def test_factory_and_public_workspace_upgrade_paths_converge(tmp_path):
    schemas = []
    for previous in ("0008_public_workspaces", "0016_factory_workers"):
        database = tmp_path / f"{previous}.db"
        migrate(database, "upgrade", previous)
        with sqlite3.connect(database) as connection:
            assert connection.execute("SELECT version_num FROM alembic_version").fetchall() == [(previous,)]
            connection.execute("INSERT INTO users (id,email,password_hash,created_at) VALUES (?,?,?,?)",
                               ("owner", "existing@example.test", "fixture", "2026-12-01"))
            if previous == "0008_public_workspaces":
                connection.execute("INSERT INTO workspaces VALUES (?,?,?,?)", ("lab", "Existing lab", "laboratory", 3))
                connection.execute("INSERT INTO workspace_members VALUES (?,?,?)", ("lab", "owner", "owner"))
            else:
                connection.execute("UPDATE users SET display_name='Prior profile' WHERE id='owner'")
                connection.execute("INSERT INTO factory_worker_heartbeats(id,role,last_seen) VALUES (?,?,?)",
                                   ("worker", "builder", "2026-12-01"))
        migrate(database, "upgrade", "head")
        with sqlite3.connect(database) as connection:
            assert connection.execute("SELECT version_num FROM alembic_version").fetchall() == [(HEAD,)]
            assert connection.execute("SELECT plan,share_new_messages FROM users WHERE id='owner'").fetchone() == ("free", 0)
            if previous == "0008_public_workspaces":
                assert connection.execute("SELECT role FROM workspace_members WHERE user_id='owner'").fetchone() == ("owner",)
            else:
                assert connection.execute("SELECT display_name FROM users WHERE id='owner'").fetchone() == ("Prior profile",)
                assert connection.execute("SELECT role FROM factory_worker_heartbeats WHERE id='worker'").fetchone() == ("builder",)
            tables = [row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            schemas.append({table: columns(connection, table) for table in tables})
            assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
    assert schemas[0] == schemas[1]


def test_worker_profile_migration_matches_production_startup(tmp_path, monkeypatch):
    from dataclasses import replace
    from sqlalchemy import create_engine
    from app import db

    database = tmp_path / "profiles.db"
    migrate(database, "upgrade", "head")
    engine = create_engine(f"sqlite:///{database}")
    monkeypatch.setattr(db, "engine", engine)
    monkeypatch.setattr(db, "settings", replace(db.settings, environment="production"))
    try:
        db.init_db()
        with sqlite3.connect(database) as connection:
            assert {"web_runtime", "resume_status"} <= columns(connection, "factory_runs")
            assert "runtimes" in columns(connection, "factory_worker_heartbeats")
            assert {"user_id", "factory_id", "lab_id", "message_id"} <= columns(connection, "intelligence_tasks")
    finally:
        engine.dispose()
    migrate(database, "downgrade", "0019_login_lockout")
    with sqlite3.connect(database) as connection:
        assert not {"web_runtime", "resume_status"} & columns(connection, "factory_runs")
        assert "runtimes" not in columns(connection, "factory_worker_heartbeats")
        assert not columns(connection, "intelligence_tasks")
