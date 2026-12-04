import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from . import signup_details

from app.api import billing, conversations
from app.db import SessionLocal
from app.models import ChatPoolCandidate, Conversation, Message
from backend.medha_data_factory.chat_intake import review_queue


def thread(client, project=None):
    return client.post("/api/conversations", json={"project_id": project}).json()["id"]


def send(client, thread_id, content):
    response = client.post(f"/api/conversations/{thread_id}/messages", json={"content": content, "web_search": False})
    assert response.status_code == 200 and '"done": true' in response.text
    return client.get(f"/api/conversations/{thread_id}/messages").json()


@pytest.fixture
def prompts(monkeypatch):
    seen = []

    async def stream(messages, model, on_usage=None):
        seen.append(messages)
        yield "simulated assistant reply"

    monkeypatch.setattr(conversations, "stream_chat", stream)
    return seen


def test_private_settings_history_export_and_sessions(signed_in, prompts):
    owner = signed_in
    outsider = TestClient(owner.app)
    assert outsider.get("/api/account").status_code == 401
    for path in ("/api/account/chats/export", "/api/account/subscription"):
        assert outsider.get(path).status_code == 401
    assert outsider.post("/api/auth/register", json=signup_details("another@example.com", "another-test-password")).status_code == 201
    settings = owner.get("/api/account").json()
    assert not settings["share_new_messages"] and not settings["display_name"]
    assert owner.patch("/api/account/profile", json={"display_name": "M", "response_preferences": "", "plan": "supporter"}).status_code == 422
    profile = {"display_name": "  Mira ", "response_preferences": "Show units."}
    assert owner.patch("/api/account/profile", json=profile).status_code == 200
    assert owner.get("/api/auth/me").json()["display_name"] == "Mira"
    assert not outsider.get("/api/account").json()["response_preferences"]
    own = thread(owner)
    owner.patch(f"/api/conversations/{own}", json={"title": "Experiments"})
    send(owner, own, "10% ΔG from the calibration")
    assert "Show units." in prompts[-1][-1]["content"] and prompts[-1][-1]["role"] == "user"
    assert "Show units." not in prompts[-1][0]["content"]
    empty = thread(owner)
    other = thread(outsider)
    send(outsider, other, "another account's notes")
    assert "Show units." not in str(prompts[-1])
    assert not owner.get("/api/conversations", params={"q": "another account's notes"}).json()
    assert [r["id"] for r in owner.get("/api/conversations", params={"q": "CALIBRATION"}).json()] == [own]
    assert [r["id"] for r in owner.get("/api/conversations", params={"q": "%"}).json()] == [own]
    assert not outsider.get("/api/conversations", params={"q": "Experiments"}).json()
    assert not outsider.post("/api/conversations/search", json={"q": "calibration"}).json()
    assert [item["id"] for item in owner.post("/api/conversations/search", json={"q": "calibration"}).json()] == [own]
    export = owner.get("/api/account/chats/export")
    assert export.headers["content-disposition"].startswith("attachment")
    records = [json.loads(line) for line in export.text.splitlines()]
    assert {r["id"] for r in records if r["type"] == "conversation"} == {own, empty}
    assert [r["content"] for r in records if r["type"] == "message"] == ["10% ΔG from the calibration", "simulated assistant reply"]
    assert other not in export.text and "Show units." not in export.text
    assert owner.get("/api/account").json()["messages"] == 2

    second_session = TestClient(owner.app)
    assert second_session.post("/api/auth/login", json={"email": "dev@example.com", "password": "local-test-password"}).status_code == 200
    assert owner.delete("/api/account/sessions").status_code == 204
    assert second_session.get("/api/account").status_code == 401
    assert owner.get("/api/account").status_code == 401
    assert outsider.get("/api/account").status_code == 200


def test_private_pool_lifecycle(signed_in, prompts, monkeypatch):
    client = signed_in
    path = "/api/account/contributions"
    own = thread(client)
    send(client, own, "Written before consent")
    assert not review_queue("", 25, None)["candidates"]
    assert client.patch(path, json={"enabled": "true"}).status_code == 422
    assert client.patch(path, json={"enabled": True}).status_code == 200
    assert client.post(f"/api/conversations/{own}/messages", json={
        "content": "skip this message", "contribute_to_pool": False, "web_search": False}).status_code == 200
    assert not review_queue("", 25, None)["candidates"]
    project = client.post("/api/projects", json={"name": "Private project", "instructions": "project-context-only"}).json()
    send(client, thread(client, project["id"]), "project prompt")
    assert not review_queue("", 25, None)["candidates"]

    outsider = TestClient(client.app)
    assert outsider.post("/api/auth/register", json=signup_details("independent@example.com", "separate-password")).status_code == 201
    outsider.patch(path, json={"enabled": True})
    other_id = send(outsider, thread(outsider), "their own prompt")[0]["id"]
    messages = send(client, own, "my contribution")
    source, reply = messages[-2:]
    assert client.get("/api/account").json()["pending_messages"] == 1
    queue = review_queue("", 25, None)["candidates"]
    assert {c["message_id"] for c in queue} == {source["id"], other_id}
    assert all("prompt" not in item for item in queue)
    monkeypatch.setattr("sys.stdout.isatty", lambda: False)
    with pytest.raises(PermissionError):
        review_queue("", 25, source["id"])
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    assert review_queue("", 25, source["id"])["prompt"] == "my contribution"
    assert client.post(f"/api/conversations/{own}/messages/{reply['id']}/regenerate", json={"web_search": False}).status_code == 200
    assert client.get("/api/account").json()["pending_messages"] == 1
    assert client.patch(f"/api/conversations/{own}/messages/{source['id']}", json={"content": "edited privately"}).status_code == 200
    with pytest.raises(ValueError):
        review_queue("", 25, source["id"])
    latest = send(client, own, "another contribution")[-2]["id"]
    client.patch(path, json={"enabled": False})
    assert client.get("/api/account").json()["pending_messages"] == 0
    assert {c["message_id"] for c in review_queue("", 25, None)["candidates"]} == {other_id}
    client.patch(path, json={"enabled": True})
    with pytest.raises(ValueError):
        review_queue("", 25, latest)
    send(client, own, "delete this chat")
    assert client.delete(f"/api/conversations/{own}").status_code == 204
    assert client.get("/api/account").json()["pending_messages"] == 0
    with SessionLocal() as db:
        assert list(db.scalars(select(ChatPoolCandidate.message_id))) == [other_id]


def test_history_search_paginates_past_recent_window(signed_in):
    owner_id = signed_in.get("/api/auth/me").json()["id"]
    with SessionLocal() as db:
        old = Conversation(user_id=owner_id, title="Old experiment")
        db.add(old)
        db.flush()
        db.add(Message(conversation_id=old.id, role="user", content="ferroelectric material"))
        db.add_all([Conversation(user_id=owner_id, title=f"Recent {n}") for n in range(65)])
        db.commit()
        oldest = old.id
    assert oldest not in [item["id"] for item in signed_in.get("/api/conversations").json()]
    assert oldest in [item["id"] for item in signed_in.get("/api/conversations?offset=60").json()]
    assert [item["id"] for item in signed_in.get("/api/conversations?q=ferroelectric").json()] == [oldest]


def test_subscription_lifecycle(signed_in, monkeypatch):
    client = signed_in
    api = "/api/account/subscription"
    assert client.get(api).json()["plan"] == "free"
    assert client.post(api + "/checkout").status_code == 503
    assert TestClient(client.app).post(api + "/portal").status_code == 401
    configured = replace(billing.settings, stripe_secret="test-only", stripe_price="price_fixture",
                         billing_origin="http://localhost:3000")
    monkeypatch.setattr(billing, "settings", configured)
    calls, subs = [], []
    links = {"checkout": "https://checkout.stripe.com/c/pay/test", "portal": "https://billing.stripe.com/p/session/test"}

    def provider(method, path, fields=None, key=""):
        calls.append((method, path, fields, key))
        if path == "customers":
            return {"id": "cus_fixture"}
        if path == "subscriptions":
            assert fields["customer"] == "cus_fixture"
            return {"data": subs}
        if path == "billing_portal/sessions":
            assert fields["customer"] == "cus_fixture"
            return {"url": links["portal"]}
        if path == "checkout/sessions/cs_fixture":
            return {"status": "open", "url": links["checkout"]}
        assert fields["line_items[0][price]"] == "price_fixture"
        assert fields["customer"] == "cus_fixture"
        assert fields["cancel_url"] == fields["success_url"] == "http://localhost:3000/settings#subscription"
        assert fields["subscription_data[metadata][medha_plan]"] == "supporter"
        assert path == "checkout/sessions" and key
        return {"url": links["checkout"], "id": "cs_fixture"}

    monkeypatch.setattr(billing, "stripe", provider)
    assert client.post(api + "/portal", json={"customer": "cus_other"}).status_code == 409
    assert client.post(api + "/checkout", json={"price": "bogus", "customer": "someone-else"}).json()["url"] == links["checkout"]
    assert client.post(api + "/checkout").json()["url"] == links["checkout"]
    assert sum(path == "checkout/sessions" for _, path, _, _ in calls) == 1
    assert client.get(api).json()["plan"] == "free"
    subs.append({"status": "active", "cancel_at_period_end": True, "metadata": {"medha_plan": "supporter"}})
    assert client.get(api).json() == {"plan": "supporter", "status": "active", "cancel_at_period_end": True,
                                      "checkout_available": False, "portal_available": True}
    assert client.post(api + "/checkout").status_code == 409
    assert client.post(api + "/portal").json()["url"] == links["portal"]
    links["portal"] = "https://untrusted.example/"
    assert client.post(api + "/portal").status_code == 502
    subs[0]["status"] = "past_due"
    assert client.get(api).json()["plan"] == "free" and not client.get(api).json()["checkout_available"]
    subs[0]["status"] = "canceled"
    assert client.get(api).json()["checkout_available"]
    monkeypatch.setattr(billing, "settings", replace(configured, billing_origin="https://other.invalid"))
    assert client.get(api).status_code == 503
