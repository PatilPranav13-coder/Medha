"""Regression coverage for public registration and signed-in chat request budgets."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import main
from app.core.config import settings
from app.db import SessionLocal, engine
from app.main import workspace_rate_limits
from app.models import AuditEvent
from safety import RateLimitExceeded, TokenBucketLimiter
from . import signup_details


def set_limits(client: TestClient, **overrides: int) -> None:
    client.app.state.rate_limits = workspace_rate_limits(replace(settings, **overrides))


def test_auth_budget_covers_signup_and_login_and_uses_connection_address(client: TestClient) -> None:
    set_limits(client, auth_requests_per_ip_per_minute=1)
    payload = signup_details("shared@example.com", "signed-in-test-password")
    assert client.post("/api/auth/register", json=payload).status_code == 201
    headers = {"X-Forwarded-For": "192.0.2.9", "Forwarded": "for=192.0.2.9"}
    blocked = client.post("/api/auth/login", json=payload, headers=headers)
    assert blocked.status_code == 429
    assert 1 <= int(blocked.headers["Retry-After"]) <= 60
    assert blocked.headers["Cache-Control"] == "no-store"
    other_address = TestClient(client.app, client=("192.0.2.8", 41000))
    assert other_address.post("/api/auth/login", json=payload).status_code == 200


@pytest.mark.parametrize("first_path", ["", "/answer/regenerate", "/question/resend"])
def test_chat_budget_tracks_authenticated_account_across_sessions_and_addresses(
    signed_in: TestClient, first_path: str
) -> None:
    personal = TestClient(signed_in.app, client=("192.0.2.25", 42000))
    login = {"email": "dev@example.com", "password": "local-test-password"}
    assert personal.post("/api/auth/login", json=login).is_success
    colleague = TestClient(signed_in.app)
    assert colleague.post("/api/auth/register", json=signup_details("colleague@example.org", "another-test-password")).is_success
    set_limits(signed_in, chat_requests_per_user_per_minute=1, chat_requests_per_ip_per_minute=10)
    # A nonexistent conversation exercises the authenticated route without calling any model.
    path = "/api/conversations/missing/messages"
    assert signed_in.post(path + first_path, json={"content": "hello"}).status_code == 404
    blocked = personal.post(path, json={"content": "hello"}, headers={"X-User-Id": "another-id"})
    assert blocked.status_code == 429
    assert 1 <= int(blocked.headers["Retry-After"]) <= 60
    assert personal.get(path).status_code == 404
    assert colleague.post(path, json={"content": "hello"}).status_code == 404


def test_unauthenticated_requests_consume_only_the_shared_ip_budget(signed_in: TestClient) -> None:
    set_limits(signed_in, chat_requests_per_ip_per_minute=2, chat_requests_per_user_per_minute=1)
    stranger = TestClient(signed_in.app)
    path = "/api/conversations/missing/messages"
    payload = {"content": "hello"}
    bogus = {"X-User-Id": signed_in.get("/api/auth/me").json()["id"]}
    assert stranger.post(path, json=payload, headers=bogus).status_code == 401
    assert signed_in.post(path, json=payload).status_code == 404
    blocked = stranger.post(path, json=payload, headers={"X-Forwarded-For": "192.0.2.30"})
    assert blocked.status_code == 429
    assert 1 <= int(blocked.headers["Retry-After"]) <= 30


def test_identity_churn_retains_active_buckets_and_reuses_idle_capacity() -> None:
    now = [0.0]
    limiter = workspace_rate_limits(replace(settings, auth_requests_per_ip_per_minute=1))["auth"]
    limiter.clock = lambda: now[0]
    limiter.max_buckets = 2
    for key in ("first", "second"):
        limiter.consume(key)
    for key in ("additional", "first"):
        with pytest.raises(RateLimitExceeded) as error:
            limiter.consume(key)
        assert error.value.retry_after == 60
    now[0] = 60.0
    limiter.consume("additional")
    with pytest.raises(RateLimitExceeded):
        limiter.consume("additional")


def test_simultaneous_requests_cannot_overspend_one_bucket() -> None:
    limiter = TokenBucketLimiter(3, 3 / 60, lambda: 1.0, retain_active=True)

    def admitted(_ordinal: int) -> bool:
        try:
            limiter.consume("one account")
            return True
        except RateLimitExceeded:
            return False

    with ThreadPoolExecutor(max_workers=12) as pool:
        assert sum(pool.map(admitted, range(30))) == 3


@pytest.mark.parametrize(("setting", "value"), [
    ("auth_requests_per_ip_per_minute", 0), ("chat_requests_per_ip_per_minute", -1),
    ("chat_requests_per_user_per_minute", 0), ("max_concurrent_generations", 0),
    ("max_queued_generations", -1), ("generation_queue_seconds", 0),
    ("generation_queue_seconds", float("nan")), ("generation_queue_seconds", float("inf")),
])
def test_invalid_capacity_settings_fail_early(setting: str, value: float) -> None:
    with pytest.raises(ValueError, match=setting.upper()):
        replace(settings, **{setting: value})


def test_audit_releases_request_connection_before_writing_off_loop(
    signed_in: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded = []
    write = main._write_audit

    def observe(*metadata: str | int) -> None:
        try:
            asyncio.get_running_loop()
            on_event_loop = True
        except RuntimeError:
            on_event_loop = False
        recorded.append((on_event_loop, engine.pool.checkedout()))
        write(*metadata)

    monkeypatch.setattr(main, "_write_audit", observe)
    chat = signed_in.post("/api/conversations", json={"mode": "research"})
    assert chat.status_code == 201
    chat_id = chat.json()["id"]
    answer = signed_in.post(f"/api/conversations/{chat_id}/messages", json={"content": "Question", "web_search": False})
    assert answer.status_code == 200 and '"done": true' in answer.text
    assert recorded == [(False, 0), (False, 0)]
    with SessionLocal() as db:
        row = db.scalars(select(AuditEvent).where(AuditEvent.request_id == answer.headers["x-request-id"])).one()
        assert row.action == "POST /api/conversations/{conversation_id}/messages"
        assert row.resource_id == chat_id and row.status_code == 200


def test_audit_failure_does_not_break_response_or_disclose_db_details(
    signed_in: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def unavailable():
        raise RuntimeError("private database detail")

    monkeypatch.setattr(main.SessionLocal, "begin", unavailable)
    result = signed_in.post("/api/conversations", json={})
    assert result.status_code == 201
    assert "audit_write_failed request=" + result.headers["x-request-id"] in caplog.text
    assert "private database detail" not in caplog.text
