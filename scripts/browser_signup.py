"""Exercise the built Next.js app through ChromeDriver on an isolated loopback CI stack."""
from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from app.api.workspaces import provision
from app.db import SessionLocal

DRIVER = "http://127.0.0.1:9515"
WEB = "http://localhost:3000"
ELEMENT = "element-6066-11e4-a52e-4f735466cecf"


def wait(check: Callable, description: str):
    end = time.monotonic() + 30
    while time.monotonic() < end:
        try:
            value = check()
            if value:
                return value
        except (URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(0.12)
    raise AssertionError(f"Timed out waiting for {description}")


def command(method: str, path: str, data: dict | None = None):
    body = json.dumps(data).encode() if data is not None else None
    request = Request(DRIVER + path, data=body, method=method, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=90 if path == "/session" else 20) as response:
        return json.load(response)["value"]


class Browser:
    def __init__(self, mobile: bool = False):
        self.mobile = mobile

    def __enter__(self):
        size = "560,850" if self.mobile else "1366,900"
        options = {"args": ["--headless=new", "--disable-dev-shm-usage", "--disable-background-networking",
                            f"--window-size={size}"]}
        if os.environ.get("CHROME_BIN"):
            options["binary"] = os.environ["CHROME_BIN"]
        caps = {"browserName": "chrome", "goog:chromeOptions": options}
        session = command("POST", "/session", {"capabilities": {"alwaysMatch": caps}})
        self.path = "/session/" + session["sessionId"]
        return self

    def __exit__(self, *_exc):
        command("DELETE", self.path)

    def element(self, selector: str) -> str:
        def find():
            rows = command("POST", self.path + "/elements", {"using": "css selector", "value": selector})
            return rows[0][ELEMENT] if rows else None
        return self.path + "/element/" + wait(find, selector)

    def click(self, selector: str) -> None:
        command("POST", self.element(selector) + "/click", {})

    def type(self, selector: str, value: str) -> None:
        command("POST", self.element(selector) + "/value", {"text": value})

    def contains(self, selector: str, text: str) -> None:
        wait(lambda: text in command("GET", self.element(selector) + "/text"), text)

    def signup(self, email: str) -> None:
        command("POST", self.path + "/url", {"url": WEB})
        self.click(".auth-switch button")
        self.type("input[name=email]", email)
        self.type("input[type=password]", "isolated-browser-fixture")
        self.contains(".signup-consent", "Medha stores")
        self.click("input[type=checkbox]")
        self.click(".auth-submit")
        if self.mobile:
            self.click("button[aria-label='Open navigation']")
        self.contains("a.profile-row", "Free")
        self.click("a.profile-row")
        self.contains("main", "haven’t joined")


def main() -> None:
    root = Path(os.environ["MEDHA_E2E_DIR"]).resolve()
    if os.environ.get("MEDHA_DATABASE_URL") != f"sqlite:///{(root / 'accounts.db').as_posix()}":
        raise RuntimeError("Use the disposable browser-test database.")
    for url in (DRIVER + "/status", WEB, "http://127.0.0.1:8000/health/live"):
        def ready():
            with urlopen(url, timeout=2) as response:
                return response.status == 200
        wait(ready, url)
    invitations = {}
    with Browser() as owner:
        owner.signup("owner@example.org")
        workspaces = {}
        with SessionLocal() as db:
            for kind, name, seats in (("laboratory", "Optics Lab", 10), ("enterprise", "Design Group", 5)):
                workspaces[name] = provision(db, kind, name, "owner@example.org", seats).id
        command("POST", owner.path + "/refresh", {})
        for name, workspace_id in workspaces.items():
            # The options are rendered from this owner's memberships.
            owner.click(f"select option[value='{workspace_id}']")
            address = owner.element("input[type=email]")
            command("POST", address + "/clear", {})
            owner.type("input[type=email]", "member@example.org")
            owner.click("form:nth-of-type(2) button.primary-button")
            secret = command("GET", owner.element("input[readonly]") + "/property/value")
            assert secret
            invitations[name] = secret
    with Browser(mobile=True) as member:
        member.signup("member@example.org")
        member.type("input[name=invitation]", "invalid-workspace-code")
        member.click("form button")
        member.contains("[role=status]", "invalid")
        for name, secret in invitations.items():
            command("POST", member.element("input[name=invitation]") + "/clear", {})
            member.type("input[name=invitation]", secret)
            member.click("form button")
            member.contains("ul", name)
        command("POST", member.path + "/refresh", {})
        member.contains("ul", "Optics Lab")
        member.contains("ul", "Design Group")
        print("Two code-free Free registrations and both private invitation flows passed in Chrome.")


if __name__ == "__main__":
    main()
