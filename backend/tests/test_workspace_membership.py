from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from threading import Barrier

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.api import auth
from app.api.workspaces import provision
from app.core.security import session_digest
from app.db import SessionLocal
from app.models import User, WorkspaceInvitation, utc_now
from . import signup_details


def client_account(app, email):
    browser = TestClient(app)
    result = browser.post("/api/auth/register", json=signup_details(email, "long-fixture-password"))
    assert result.status_code == 201
    assert result.json()["plan"] == "free"
    return browser


def csrf(client):
    return {"X-CSRF-Token": client.get("/api/workspaces").json()["csrf_token"]}


def make_workspace(kind):
    with SessionLocal() as db:
        return provision(db, kind, "Research group", "dev@example.com", 10 if kind == "laboratory" else 5).id


def test_code_free_signup_and_consent_gate(client):
    notice = client.get("/api/auth/consent-notice").json()
    assert notice["notice"].startswith("Nivaru stores") and notice["version"] == "workspace-nivaru-v3"
    personal = {"email": "student@example.org", "password": "long-fixture-password"}
    for body in (personal, {**personal, "consent": True, "consent_version": "obsolete"}):
        assert client.post("/api/auth/register", json=body).status_code == 400
    enrolled = client.post("/api/auth/register", json={**personal, "consent": True, "consent_version": notice["version"],
                            "role": "owner", "plan": "enterprise", "workspace_id": "fake"})
    assert enrolled.status_code == 201
    assert enrolled.json()["plan"] == client.get("/api/auth/me").json()["plan"] == "free"
    assert client.get("/api/workspaces").json()["workspaces"] == []
    with SessionLocal() as db:
        user = db.get(User, enrolled.json()["id"])
        assert user.consent_version == notice["version"] and user.consent_at is not None
    assert client.post("/api/auth/logout").status_code == 204
    assert client.post("/api/auth/login", json=personal).json()["plan"] == "free"


@pytest.mark.parametrize("kind", ["laboratory", "enterprise"])
def test_private_membership_requires_the_owners_invitation(signed_in, kind):
    workspace = make_workspace(kind)
    path = f"/api/workspaces/{workspace}/invitations"
    recipient = {"email": "Researcher@example.org"}
    owner_csrf = csrf(signed_in)
    assert signed_in.post(path, json=recipient).status_code == 403
    issued = signed_in.post(path, json=recipient, headers=owner_csrf)
    assert issued.status_code == 201 and issued.headers["cache-control"] == "no-store"
    token = issued.json()["token"]
    with SessionLocal() as db:
        invite = db.scalar(select(WorkspaceInvitation))
        assert len(token) >= 43 and invite.token_hash == session_digest(token)
        assert invite.token_hash != token
    join = "/api/workspaces/join"
    outsider = TestClient(signed_in.app)
    assert outsider.post(join, json={"token": token}).status_code == 401
    assert signed_in.post(join, json={"token": token}, headers=owner_csrf).status_code == 400
    # Supplying the real token to registration still creates only a personal account.
    payload = {**signup_details(recipient["email"], "sufficiently long password"), "invite_code": token}
    assert outsider.post("/api/auth/register", json=payload).status_code == 201
    assert outsider.get("/api/workspaces").json()["workspaces"] == []
    header = csrf(outsider)
    assert outsider.post(join, json={"token": token}, headers=owner_csrf).status_code == 403
    assert outsider.post(join, json={"token": workspace}, headers=header).status_code == 400
    assert outsider.post(join, json={"token": token}, headers=header).status_code == 200
    assert outsider.post(join, json={"token": token}, headers=header).status_code == 400
    assert outsider.get("/api/workspaces").json()["workspaces"] == [
        {"id": workspace, "name": "Research group", "kind": kind, "role": "member"}]
    assert outsider.get("/api/auth/me").json()["plan"] == "free"
    assert outsider.post(path, json=recipient, headers=header).status_code == 403
    assert outsider.request("DELETE", path, json=recipient, headers=header).status_code == 403
    private_project = signed_in.post("/api/projects", json={"name": "Unshared work"}).json()["id"]
    assert outsider.get(f"/api/projects/{private_project}/documents").status_code == 404


def test_revocation_rotation_expiry_and_workspace_isolation(signed_in):
    workspace = make_workspace("enterprise")
    other = make_workspace("laboratory")
    path = f"/api/workspaces/{workspace}/invitations"
    recipient = {"email": "teammate@example.org"}
    account = client_account(signed_in.app, recipient["email"])
    headers, member_headers = csrf(signed_in), csrf(account)

    def issue():
        return signed_in.post(path, headers=headers, json=recipient).json()["token"]

    def join(token):
        return account.post("/api/workspaces/join", headers=member_headers, json={"token": token}).status_code

    old, rotated = issue(), issue()
    assert join(old) == 400
    assert signed_in.request("DELETE", path, headers=headers, json=recipient).is_success
    assert join(rotated) == 400
    expired = issue()
    with SessionLocal() as db:
        db.get(WorkspaceInvitation, session_digest(expired)).expires_at = utc_now() - timedelta(seconds=1)
        db.commit()
    assert join(expired) == 400
    kept = issue()
    signed_in.request("DELETE", f"/api/workspaces/{other}/invitations", headers=headers, json=recipient)
    assert join(kept) == 200
    assert signed_in.post(path, headers=headers, json=recipient).status_code == 409


def test_recreated_account_cannot_redeem_old_invitations(signed_in):
    workspace = make_workspace("laboratory")
    address = "former@example.org"
    client_account(signed_in.app, address)
    invitation = signed_in.post(f"/api/workspaces/{workspace}/invitations", json={"email": address},
                                headers=csrf(signed_in)).json()["token"]
    with SessionLocal() as db:
        db.delete(db.scalar(select(User).where(User.email == address)))
        db.commit()
    replacement = client_account(signed_in.app, address)
    assert replacement.post("/api/workspaces/join", json={"token": invitation}, headers=csrf(replacement)).status_code == 400


def test_provisioning_requires_existing_owner_and_catalogue_minimum(signed_in):
    with SessionLocal() as db:
        for kind, seats in (("enterprise", 4), ("laboratory", 9), ("personal", 10)):
            with pytest.raises(ValueError):
                provision(db, kind, "Private", "dev@example.com", seats)
        with pytest.raises(ValueError):
            provision(db, "enterprise", "Private", "missing@example.org", 5)
    assert signed_in.post("/api/workspaces", json={"kind": "enterprise", "seats": 5}).status_code == 405


def test_concurrent_requests_respect_account_and_workspace_caps(signed_in, monkeypatch):
    monkeypatch.setattr(auth, "settings", replace(auth.settings, max_users=2))
    def race(function):
        barrier = Barrier(2)
        def attempt(i):
            browser = TestClient(signed_in.app)
            barrier.wait(timeout=10)
            return function(browser, i)
        with ThreadPoolExecutor(max_workers=2) as pool:
            return sorted(pool.map(attempt, [1, 2]))

    assert race(lambda c, i: c.post("/api/auth/register", json=signup_details(
        f"new{i}@example.org", "long-fixture-password")).status_code) == [201, 503]
    workspace = make_workspace("enterprise")
    path = f"/api/workspaces/{workspace}/invitations"
    headers = csrf(signed_in)
    for i in range(3):
        assert signed_in.post(path, json={"email": f"reserved{i}@example.org"}, headers=headers).status_code == 201
    def invite(browser, i):
        browser.cookies.update(signed_in.cookies)
        return browser.post(path, json={"email": f"last{i}@example.org"}, headers=headers).status_code
    assert race(invite) == [201, 409]
