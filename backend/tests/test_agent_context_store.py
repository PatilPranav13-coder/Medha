"""Bounded private context storage, including competing SQLite transactions."""
from __future__ import annotations

import hashlib
import json
import secrets
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from sqlalchemy import event, func, select

from app.agent.context_store import (
    MAX_CONTENT_BYTES, MAX_RUN_CONTENT_BYTES, MAX_RUN_CONTENT_ENTRIES,
    get_content, preview_content, store_content,
)
from app.agent.models import AgentContent, AgentRun
from app.agent.queue import claim_next, fenced_run
from app.agent.schemas import RunCreate
from app.agent.service import create_run
from app.gateway.models import ModelProfile
from .test_agent_queue import isolated_agent_database, new_run


@pytest.fixture
def database(tmp_path):
    with isolated_agent_database(tmp_path) as factory:
        yield factory


def _count(db, run_id):
    return db.scalar(select(func.count()).select_from(AgentContent).where(AgentContent.run_id == run_id))


def _row(db, run_id, digest):
    return db.scalar(select(AgentContent).where(AgentContent.run_id == run_id, AgentContent.sha256 == digest))


def test_content_hash_is_raw_sanitized_utf8_and_slices_are_unicode_characters(database):
    run_id = new_run(database)
    content = 'Quoted "evidence"\nΩ🙂漢字 and a combining e\u0301.'
    with database() as db:
        digest = store_content(db, "owner-one", run_id, content)
        assert digest == hashlib.sha256(content.encode("utf-8")).hexdigest()
        assert digest != hashlib.sha256(json.dumps(content).encode()).hexdigest()
        offset = content.index("Ω")
        part = get_content(db, "owner-one", run_id, digest, offset, 3)
        assert part["text"] == "Ω🙂漢"
        assert part["next_offset"] == offset + 3
        assert part["offset"] == offset
        assert part["total_characters"] == len(content)
        assert part["sha256"] == digest and part["tainted"] is True
        assert part["truncated"] is True
        final = get_content(db, "owner-one", run_id, digest, len(content), 1)
        assert final["text"] == "" and final["next_offset"] == len(content)
        assert final["truncated"] is False


def test_empty_content_roundtrips_and_deduplicates(database):
    run_id = new_run(database)
    with database() as db:
        digest = store_content(db, "owner-one", run_id, "")
        assert store_content(db, "owner-one", run_id, "") == digest
        result = get_content(db, "owner-one", run_id, digest)
        assert result["text"] == "" and result["total_characters"] == result["next_offset"] == 0
        assert _count(db, run_id) == 1


def test_content_and_checkpoint_roll_back_together_without_an_internal_commit(database):
    run_id = new_run(database)
    claim = claim_next(database)
    with database() as db:
        previous_version = db.get(AgentRun, run_id).version
    with database() as db:
        run = fenced_run(db, claim)
        fenced_version = run.version
        run.checkpoint = {"phase": "act", "note": "Uncommitted checkpoint"}
        digest = store_content(db, "owner-one", run_id, "Uncommitted tool result")
        assert _row(db, run_id, digest) is not None
        assert run.version == fenced_version
        # Closing this caller-owned transaction must discard both writes.
    with database() as db:
        assert _count(db, run_id) == 0
        run = db.get(AgentRun, run_id)
        assert run.version == previous_version
        assert "note" not in run.checkpoint
    with database() as db:
        run = fenced_run(db, claim)
        run.checkpoint = {"phase": "act", "note": "Published checkpoint"}
        digest = store_content(db, "owner-one", run_id, "Published result")
        db.commit()
    with database() as db:
        assert db.get(AgentRun, run_id).checkpoint["note"] == "Published checkpoint"
        assert get_content(db, "owner-one", run_id, digest)["text"] == "Published result"


def test_owner_is_checked_before_any_content_lookup_or_parameter_information(database):
    run_id = new_run(database)
    with database() as db:
        digest = store_content(db, "owner-one", run_id, "Private evidence")
        db.commit()
    queries = []
    engine = database.kw["bind"]

    def capture(_connection, _cursor, statement, _parameters, _context, _many):
        queries.append(statement.lower())

    event.listen(engine, "before_cursor_execute", capture)
    try:
        with database() as db:
            operations = [
                lambda: get_content(db, "owner-two", run_id, digest),
                lambda: get_content(db, "owner-two", run_id, "invalid", offset=-1),
                lambda: store_content(db, "owner-two", run_id, "Injected content"),
                lambda: preview_content(db, "owner-two", run_id, "Long private text" * 100),
                lambda: get_content(db, "owner-two", "missing-run", digest),
            ]
            for operation in operations:
                with pytest.raises(ValueError, match="^not_found$"):
                    operation()
        assert queries and not any("agent_contents" in statement for statement in queries)
    finally:
        event.remove(engine, "before_cursor_execute", capture)


def test_digest_cannot_be_fetched_from_another_run_even_with_the_same_owner(database):
    first, second = new_run(database), new_run(database)
    with database() as db:
        other_owner = create_run(db, "owner-two", RunCreate(goal="Another owner's task")).id
        digest = store_content(db, "owner-one", first, "Private source")
        db.commit()
        for owner, run_id in (("owner-one", second), ("owner-two", other_owner)):
            for requested in (digest, "0" * 64):
                with pytest.raises(ValueError, match="^not_found$"):
                    get_content(db, owner, run_id, requested)
        # Identical text in another authorized run gets its own owner-bound row.
        assert store_content(db, "owner-two", other_owner, "Private source") == digest
        assert _count(db, first) == _count(db, other_owner) == 1


def test_mismatched_row_owner_is_never_returned_or_overwritten(database):
    run_id = new_run(database)
    content = "A deliberately inconsistent ownership record"
    digest = hashlib.sha256(content.encode()).hexdigest()
    with database() as db:
        db.add(AgentContent(user_id="owner-two", run_id=run_id, sha256=digest,
                            kind="tool_result", content=content, tainted=True))
        db.commit()
        with pytest.raises(ValueError, match="^not_found$"):
            get_content(db, "owner-one", run_id, digest)
        with pytest.raises(ValueError, match="^not_found$"):
            store_content(db, "owner-one", run_id, content)


@pytest.mark.parametrize("digest", [None, b"a" * 64, "a" * 63, "a" * 65, "A" * 64, "g" * 64, "a" * 64 + "\n"])
def test_invalid_digest_is_rejected(database, digest):
    run_id = new_run(database)
    with database() as db:
        with pytest.raises(ValueError, match="^invalid_content_hash$"):
            get_content(db, "owner-one", run_id, digest)


@pytest.mark.parametrize("offset,length", [(-1, 10), (True, 10), (1.5, 10), ("1", 10),
                                          (0, 0), (0, -1), (0, True), (0, 8193), (0, 1.5),
                                          (MAX_CONTENT_BYTES + 1, 1)])
def test_fetch_ranges_are_strictly_bounded(database, offset, length):
    run_id = new_run(database)
    with database() as db:
        digest = store_content(db, "owner-one", run_id, "abcdef")
        with pytest.raises(ValueError, match="^invalid_content_range$"):
            get_content(db, "owner-one", run_id, digest, offset, length)
        with pytest.raises(ValueError, match="^invalid_content_range$"):
            get_content(db, "owner-one", run_id, digest, offset=7)


@pytest.mark.parametrize("content", [None, 123, b"text", "bad\0text", "\ud800"])
def test_content_requires_portable_valid_utf8_text(database, content):
    run_id = new_run(database)
    with database() as db:
        with pytest.raises(ValueError, match="^invalid_content$"):
            store_content(db, "owner-one", run_id, content)
        assert _count(db, run_id) == 0


def test_object_limit_counts_utf8_bytes_instead_of_characters(database):
    run_id = new_run(database)
    content = "🙂" * (MAX_CONTENT_BYTES // 4)
    with database() as db:
        digest = store_content(db, "owner-one", run_id, content)
        assert get_content(db, "owner-one", run_id, digest, length=1)["text"] == "🙂"
        with pytest.raises(ValueError, match="^content_too_large$"):
            store_content(db, "owner-one", run_id, content + "🙂")
        assert _count(db, run_id) == 1


@pytest.mark.parametrize("kind,tainted,error", [("", True, "invalid_content_kind"),
    ("x" * 33, True, "invalid_content_kind"), ("../file", True, "invalid_content_kind"),
    (None, True, "invalid_content_kind"), ("tool_result", 1, "invalid_taint"),
    ("tool_result", "false", "invalid_taint")])
def test_metadata_is_validated_without_echoing_values(database, kind, tainted, error):
    run_id = new_run(database)
    with database() as db:
        with pytest.raises(ValueError, match=f"^{error}$"):
            store_content(db, "owner-one", run_id, "A source", kind, tainted)


def test_corrupted_content_cannot_be_fetched_or_replaced_via_dedup(database):
    run_id = new_run(database)
    with database() as db:
        digest = store_content(db, "owner-one", run_id, "Original evidence")
        _row(db, run_id, digest).content = "Tampered evidence"
        db.commit()
    with database() as db:
        with pytest.raises(ValueError, match="^content_integrity_error$"):
            get_content(db, "owner-one", run_id, digest, length=1)
        with pytest.raises(ValueError, match="^content_integrity_error$"):
            store_content(db, "owner-one", run_id, "Original evidence")
        assert _row(db, run_id, digest).content == "Tampered evidence"


def test_deduplication_can_promote_but_never_clear_taint(database):
    run_id = new_run(database)
    content = "Evidence that later arrives from an untrusted tool"
    with database() as db:
        digest = store_content(db, "owner-one", run_id, content, kind="note", tainted=False)
        assert get_content(db, "owner-one", run_id, digest)["tainted"] is False
        assert store_content(db, "owner-one", run_id, content, tainted=True) == digest
        assert store_content(db, "owner-one", run_id, content, tainted=False) == digest
        assert get_content(db, "owner-one", run_id, digest)["tainted"] is True
        assert preview_content(db, "owner-one", run_id, content, max_chars=16, tainted=False)["tainted"] is True
        assert preview_content(db, "owner-one", run_id, content, max_chars=4000, tainted=False)["tainted"] is True
        assert _count(db, run_id) == 1


@pytest.mark.parametrize("max_chars", [16, 17, 64, 4000])
def test_large_previews_keep_bounded_head_tail_and_fetchable_full_content(database, max_chars):
    run_id = new_run(database)
    content = "HEAD🌕-" + "é" * 10_000 + "-TAIL漢字"
    with database() as db:
        result = preview_content(db, "owner-one", run_id, content, max_chars=max_chars)
        assert result["truncated"] is True
        assert len(result["text"]) <= max_chars
        assert result["head"] and content.startswith(result["head"])
        assert result["tail"] and content.endswith(result["tail"])
        assert result["text"].startswith(result["head"]) and result["text"].endswith(result["tail"])
        assert "[truncated]" in result["text"]
        assert result["sha256"] == hashlib.sha256(content.encode()).hexdigest()
        offset, parts = 0, []
        while offset < len(content):
            part = get_content(db, "owner-one", run_id, result["sha256"], offset=offset)
            parts.append(part["text"])
            offset = part["next_offset"]
        assert "".join(parts) == content


def test_small_preview_does_not_consume_storage_quota(database):
    run_id = new_run(database)
    with database() as db:
        result = preview_content(db, "owner-one", run_id, "A short note.", tainted=False)
        assert result["text"] == result["head"] == "A short note."
        assert result["tail"] == "" and result["truncated"] is False
        assert result["tainted"] is False and _count(db, run_id) == 0


@pytest.mark.parametrize("limit", [0, 15, 65_537, True, 16.0, "64"])
def test_preview_limit_is_strict_and_bounded(database, limit):
    run_id = new_run(database)
    with database() as db:
        with pytest.raises(ValueError, match="^invalid_preview_bound$"):
            preview_content(db, "owner-one", run_id, "Preview content", max_chars=limit)


def test_known_profile_credentials_are_redacted_before_hash_storage_and_preview(database, monkeypatch, caplog):
    run_id = new_run(database)
    credential = secrets.token_urlsafe(32)
    env_name = "MEDHA_CONTEXT_TEST_CREDENTIAL"
    monkeypatch.setenv(env_name, credential)
    raw = json.dumps({credential: "Untrusted tool field", "text": credential + " trailing evidence " * 20})
    expected = raw.replace(credential, "[REDACTED]")
    with database() as db:
        db.add(ModelProfile(id="context-profile", provider="openai_compat", base_url="https://fixture.invalid/v1",
                            model="fixture-model", api_key_env=env_name, tier="cheap", enabled=True))
        db.flush()
        digest = store_content(db, "owner-one", run_id, raw)
        assert digest == hashlib.sha256(expected.encode()).hexdigest()
        assert _row(db, run_id, digest).content == expected
        retrieved = get_content(db, "owner-one", run_id, digest)
        small = preview_content(db, "owner-one", run_id, credential, max_chars=4000)
        large = preview_content(db, "owner-one", run_id, raw, max_chars=32)
        assert retrieved["text"] == expected
        assert small["text"] == "[REDACTED]"
        assert credential not in json.dumps([retrieved, small, large]) + caplog.text
        assert _count(db, run_id) == 1


def test_newly_recognized_credential_cannot_be_read_from_older_content(database, monkeypatch):
    run_id = new_run(database)
    later_credential = secrets.token_urlsafe(32)
    with database() as db:
        digest = store_content(db, "owner-one", run_id, later_credential)
        db.commit()
    monkeypatch.setenv("MEDHA_AI_API_KEY", later_credential)
    with database() as db:
        with pytest.raises(ValueError, match="^credential_content_rejected$"):
            get_content(db, "owner-one", run_id, digest)


def test_entry_quota_allows_dedup_and_does_not_rollback_callers_other_writes(database):
    run_id = new_run(database)
    with database() as db:
        for index in range(MAX_RUN_CONTENT_ENTRIES):
            store_content(db, "owner-one", run_id, f"Small entry {index}")
        digest = store_content(db, "owner-one", run_id, "Small entry 0", tainted=False)
        with pytest.raises(ValueError, match="^content_quota_exhausted$"):
            store_content(db, "owner-one", run_id, "One entry too many")
        assert _count(db, run_id) == MAX_RUN_CONTENT_ENTRIES
        assert get_content(db, "owner-one", run_id, digest)["text"] == "Small entry 0"
        db.commit()
    with database() as db:
        assert _count(db, run_id) == MAX_RUN_CONTENT_ENTRIES


def test_total_byte_quota_counts_multibyte_content_and_dedup_is_free(database):
    run_id = new_run(database)
    content = "é" * (MAX_CONTENT_BYTES // 2 - 1)
    with database() as db:
        for index in range(8):
            store_content(db, "owner-one", run_id, content + f"{index:02}")
        assert sum(len(row.content.encode()) for row in db.scalars(select(AgentContent))) == MAX_RUN_CONTENT_BYTES
        assert store_content(db, "owner-one", run_id, content + "00")
        with pytest.raises(ValueError, match="^content_quota_exhausted$"):
            store_content(db, "owner-one", run_id, "x")
        assert _count(db, run_id) == 8


def test_competing_identical_writes_deduplicate_and_preserve_taint(database):
    run_id = new_run(database)
    barrier = Barrier(8)
    content = "Shared concurrent content" * 500

    def store(index):
        barrier.wait(timeout=10)
        with database() as db:
            digest = store_content(db, "owner-one", run_id, content, tainted=index != 0)
            db.commit()
            return digest

    with ThreadPoolExecutor(max_workers=8) as pool:
        hashes = list(pool.map(store, range(8)))
    assert len(set(hashes)) == 1
    with database() as db:
        assert _count(db, run_id) == 1
        assert get_content(db, "owner-one", run_id, hashes[0])["tainted"] is True


@pytest.mark.parametrize("quota", ["bytes", "entries"])
def test_competing_writers_cannot_overrun_the_last_quota_slot(database, quota):
    run_id = new_run(database)
    with database() as db:
        if quota == "bytes":
            for index in range(7):
                store_content(db, "owner-one", run_id, str(index) * MAX_CONTENT_BYTES)
        else:
            for index in range(MAX_RUN_CONTENT_ENTRIES - 1):
                store_content(db, "owner-one", run_id, f"Existing {index}")
        db.commit()
    barrier = Barrier(6)

    def compete(index):
        barrier.wait(timeout=10)
        content = chr(ord("a") + index) * MAX_CONTENT_BYTES if quota == "bytes" else f"Contender {index}"
        try:
            with database() as db:
                store_content(db, "owner-one", run_id, content)
                db.commit()
            return "stored"
        except ValueError as issue:
            return str(issue)

    with ThreadPoolExecutor(max_workers=6) as pool:
        outcomes = list(pool.map(compete, range(6)))
    assert outcomes.count("stored") == 1
    assert outcomes.count("content_quota_exhausted") == 5
    with database() as db:
        rows = list(db.scalars(select(AgentContent).where(AgentContent.run_id == run_id)))
        assert len(rows) <= MAX_RUN_CONTENT_ENTRIES
        assert sum(len(row.content.encode()) for row in rows) <= MAX_RUN_CONTENT_BYTES
