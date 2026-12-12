"""Account-level protection through the public workspace login endpoint."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

from fastapi.testclient import TestClient
from sqlalchemy import select

from app.api import auth
from app.db import SessionLocal
from app.main import app, settings, workspace_rate_limits
from app.models import User
from . import signup_details

EMAIL = "account@example.org"
PASSWORD = "test-account-password"
PATH = "/api/auth/login"


def attempt(client: TestClient, password: str, email: str = EMAIL):
    return client.post(PATH, json={"email": email, "password": password})


def register(client: TestClient, email: str = EMAIL) -> None:
    app.state.rate_limits = workspace_rate_limits(replace(settings, auth_requests_per_ip_per_minute=100))
    assert client.post("/api/auth/register", json=signup_details(email, PASSWORD)).status_code == 201
    assert client.post("/api/auth/logout").status_code == 204


def stored_state() -> tuple[int, int]:
    with SessionLocal() as db:
        return tuple(db.execute(select(User.failed_login_count, User.login_locked_until)
                                .where(User.email == EMAIL)).one())


def test_backoff_caps_expires_and_resets(client, monkeypatch):
    register(client)
    register(client, "other@example.org")
    clock = 1_800_000_000
    monkeypatch.setattr(auth, "time", lambda: clock)
    for _ in range(4):
        assert attempt(client, "wrong").status_code == 401
    assert stored_state() == (4, 0)
    for count, seconds in enumerate((60, 120, 240, 480, 960, 1920, 3600, 3600), start=5):
        response = attempt(client, "wrong", EMAIL.upper())
        assert response.status_code == 401 and "set-cookie" not in response.headers
        deadline = clock + seconds
        assert stored_state() == (min(count, 11), deadline)
        clock = deadline - 1
        denied = attempt(client, PASSWORD)
        assert denied.status_code == 401 and denied.json() == response.json()
        assert "set-cookie" not in denied.headers
        assert stored_state() == (min(count, 11), deadline)
        if count == 5:
            assert attempt(client, PASSWORD, "other@example.org").status_code == 200
            assert client.post("/api/auth/logout").status_code == 204
            # Resetting the process-local limiter cannot clear an account lock.
            app.state.rate_limits = workspace_rate_limits(replace(settings, auth_requests_per_ip_per_minute=100))
            assert attempt(client, PASSWORD).status_code == 401
        clock = deadline
    assert attempt(client, PASSWORD).status_code == 200
    assert client.get("/api/auth/me").json()["email"] == EMAIL
    assert stored_state() == (0, 0)
    assert attempt(client, "wrong").status_code == 401 and stored_state() == (1, 0)


def test_unknown_address_runs_verifier_and_returns_same_response(client, monkeypatch):
    register(client)
    calls = []
    verify = auth.verify_password

    def measured(password: str, encoded: str) -> bool:
        calls.append(True)
        return verify(password, encoded)

    monkeypatch.setattr(auth, "verify_password", measured)
    known = attempt(client, "wrong")
    unknown = attempt(client, "wrong", "missing@example.org")
    assert known.status_code == unknown.status_code == 401 and known.json() == unknown.json()
    assert len(calls) == 2 and "set-cookie" not in unknown.headers
    assert stored_state() == (1, 0)


def test_password_change_during_verification_invalidates_old_login(client, monkeypatch):
    register(client)
    verify = auth.verify_password

    def rotate_after_check(password: str, encoded: str) -> bool:
        result = verify(password, encoded)
        with SessionLocal.begin() as db:
            user = db.scalars(select(User).where(User.email == EMAIL)).one()
            user.password_hash = auth.hash_password("replacement-test-password")
        return result

    monkeypatch.setattr(auth, "verify_password", rotate_after_check)
    denied = attempt(client, PASSWORD)
    assert denied.status_code == 401 and "set-cookie" not in denied.headers
    assert stored_state() == (0, 0)
    monkeypatch.setattr(auth, "verify_password", verify)
    assert attempt(client, "replacement-test-password").status_code == 200


def test_simultaneous_failures_are_counted_once_each(client, monkeypatch):
    register(client)
    barrier = Barrier(5)
    verify = auth.verify_password

    def synchronized(password: str, encoded: str) -> bool:
        result = verify(password, encoded)
        barrier.wait(timeout=30)
        return result

    monkeypatch.setattr(auth, "verify_password", synchronized)
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(attempt, client, "wrong") for _ in range(5)]
        assert all(f.result(timeout=45).status_code == 401 for f in futures)
    assert stored_state()[0] == 5
    monkeypatch.setattr(auth, "verify_password", verify)
    assert attempt(client, PASSWORD).status_code == 401
