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
    timeout = {"/session": 90, "/status": 2}.get(path, 20)
    with urlopen(request, timeout=timeout) as response:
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
        # Both CI callers launch ChromeDriver asynchronously. Retry only the
        # read-only probe, since retrying POST /session can create two sessions.
        wait(lambda: command("GET", "/status").get("ready") is True, "ChromeDriver readiness")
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

    def evaluate(self, script: str, *args: object):
        return command("POST", self.path + "/execute/sync", {"script": script, "args": list(args)})

    def viewport(self, width: int, height: int, hinge: str | None = None) -> None:
        metrics = {
            "mobile": width < 1200, "width": width, "height": height,
            "deviceScaleFactor": 1, "screenWidth": width, "screenHeight": height,
        }
        if hinge:
            metrics["displayFeature"] = {"orientation": hinge, "offset": 540, "maskLength": 34}
        command("POST", self.path + "/goog/cdp/execute", {
            "cmd": "Emulation.setDeviceMetricsOverride", "params": metrics,
        })

    def signup(self, email: str) -> None:
        command("POST", self.path + "/url", {"url": WEB})
        self.contains(".nivaru-brand", "Nivaru")
        assert self.evaluate("return document.title.startsWith('Nivaru')")
        self.click(".auth-switch button")
        self.type("input[name=email]", email)
        self.type("input[type=password]", "isolated-browser-fixture")
        self.contains(".signup-consent", "Nivaru stores")
        self.click("input[type=checkbox]")
        self.click(".auth-submit")
        if self.mobile:
            self.click("button[aria-label='Open navigation']")
        self.contains("a.profile-row", "Free")
        self.click("a.profile-row")
        self.contains("main", "haven’t joined")


def check_memory_controls(browser: Browser) -> None:
    """Keep a project note scoped while rotating, filtering and cancelling deletion."""
    browser.click("button[aria-label='Add memory']")
    browser.contains(".memory-form", "This project only")
    browser.type(".memory-form input[name=label]", "Energy units")
    browser.type(".memory-form textarea", "Show capacitor energy")
    browser.click(".memory-form select option[value=technical]")
    browser.viewport(390, 844)
    browser.element("main[data-layout='compact'] .memory-form")
    assert browser.evaluate("return document.querySelector('.memory-form textarea').value === 'Show capacitor energy'")
    browser.viewport(1440, 900)
    browser.element("main[data-layout='wide'] .memory-form")
    browser.click(".memory-form button[type=submit]")
    browser.contains(".memory-row summary", "Energy units")
    assert browser.evaluate("return !document.querySelector('.memory-row').open")
    browser.click(".memory-row summary")
    browser.click("button[aria-label='Edit memory Energy units']")
    browser.contains(".memory-form", "Save changes")
    command("POST", browser.element(".memory-form textarea") + "/clear", {})
    browser.type(".memory-form textarea", "Show capacitor energy in joules")
    browser.click(".memory-form button[type=submit]")
    browser.contains(".memory-row", "Show capacitor energy in joules")
    browser.click("button[aria-label='Delete memory Energy units']")
    browser.contains(".memory-form", "Delete memory?")
    browser.click(".memory-form .secondary-button")
    browser.type("input[aria-label='Search memories']", "JOULES")
    browser.contains(".memory-row", "Energy units")
    browser.type("input[aria-label='Search memories']", "X")
    browser.contains(".memory-section", "No memories match")
    print("Chrome kept a project memory scoped through rotation, editing, cancelled deletion and search.")


def check_chat_tools(browser: Browser) -> None:
    """Exercise saved chat controls and real Markdown rendering without a model."""
    browser.element(".thread-title:enabled")
    # Send line breaks as Shift+Enter so the desktop editor keeps one message.
    newline = "\ue008\ue007\ue000"
    code = "print('Orbit')\nprint('" + "Deep space " * 12 + "Orbit')"
    message = "12 ohms and 2 amperes. Find voltage.\n\n~~~python\n" + code + "\n~~~"
    browser.type(".composer textarea", message.replace("\n", newline))
    browser.click("button[aria-label='Send message']")
    browser.contains(".code-tools .language-label", "python")
    browser.click("button[aria-label='Find in chat']:enabled")
    browser.type(".thread-find input", "orbit")
    browser.contains(".thread-find [role=status]", "1 / 2")
    browser.click("button[aria-label='Next match']")
    browser.contains(".thread-find [role=status]", "2 / 2")
    wait(lambda: browser.evaluate("return document.querySelector('.search-target pre').scrollLeft > 0"),
         "the matching end of the long line")
    browser.click("button[aria-label='Close find']")
    browser.click("button[aria-label='Wrap lines']")
    browser.element(".code-frame.wrapped")
    assert browser.evaluate("const p = document.querySelector('.code-frame'); return p.scrollWidth <= p.clientWidth")
    browser.evaluate("""
        Object.defineProperty(navigator, 'clipboard', {configurable: true, value: {
            writeText: async text => { window.copiedSnippet = text; }
        }});
    """)
    browser.click("button[aria-label='Copy code']")
    assert browser.evaluate("return window.copiedSnippet === arguments[0]", code)
    browser.evaluate("delete navigator.clipboard; delete window.copiedSnippet")

    browser.type(".composer textarea", "Draft notes")
    browser.click(".thread-title:enabled")
    browser.element(".chat-actions input")
    browser.evaluate("document.querySelector('.chat-actions input').select()")
    browser.type(".chat-actions input", "Resistor notes")
    browser.click(".chat-actions .primary-button:enabled")
    browser.contains(".thread-title", "Resistor notes")
    browser.contains(".conversation-row.selected", "Resistor notes")
    browser.click(".conversation-row.selected .row-actions")
    browser.click(".request-delete")
    browser.click(".chat-actions .secondary-button")
    browser.click("button[aria-label='Close chat actions']")
    assert browser.evaluate("return document.querySelector('.composer textarea').value === 'Draft notes'")
    browser.element(".from-user .code-block")
    # Earlier clients sometimes used a private memory command as the title.
    # Mimic a legacy title and check every new place a title is displayed.
    browser.click(".thread-title")
    browser.element(".chat-actions input")
    browser.evaluate("document.querySelector('.chat-actions input').select()")
    browser.type(".chat-actions input", "Remember private fixture")
    browser.click(".chat-actions .primary-button:enabled")
    browser.contains(".thread-title", "Private conversation")
    browser.contains(".conversation-row.selected", "Private conversation")
    browser.click(".conversation-row.selected .row-actions")
    browser.element(".chat-actions input")
    assert browser.evaluate("return document.querySelector('.chat-actions input').value === 'Private conversation'")
    browser.click(".request-delete")
    browser.contains(".delete-explanation", "Private conversation")
    assert browser.evaluate("return !document.querySelector('main').innerHTML.includes('private fixture')")
    browser.click("button[aria-label='Close chat actions']")
    print("Chrome found and copied code, renamed the chat and cancelled deletion without losing the draft.")


def check_project_attachment(browser: Browser, root: Path) -> None:
    """Start a project from a personal chat without losing or sending a draft."""
    browser.viewport(390, 844)
    browser.element("button[aria-label='Send message']")
    browser.contains(".from-user .message-avatar", "M")
    draft = "Unsent measurement notes"
    browser.type(".composer textarea", draft)
    browser.click("button[aria-label='Attach a project file']:enabled")
    browser.click("button[aria-label='Cancel attachment']")
    assert browser.evaluate("return document.querySelector('.composer textarea').value") == draft

    browser.click("button[aria-label='Attach a project file']")
    file = root / "measurements.txt"
    file.write_text("Reference measurement in a private project.", encoding="utf-8")
    browser.type(".attach-form input[type=file]", str(file))
    browser.type(".attach-form input[maxlength]", "Field measurements")
    browser.click(".attach-form .primary-button:enabled")
    browser.contains(".upload-notice[data-state=saved]", file.name)
    browser.contains(".project-name", "Field measurements")
    assert browser.evaluate("return !document.querySelector('.message-row')")
    assert browser.evaluate("return document.querySelector('.composer textarea').value") == draft
    browser.click("button[aria-label='Toggle context panel']")
    browser.contains(".document-meta", file.name)
    browser.click("button[aria-label='Close context panel']")
    browser.click("button[aria-label='Open navigation']")
    browser.click(".project-row:first-child")
    browser.element("button[aria-label='Open navigation'][aria-expanded=false]")
    assert browser.evaluate("return !document.querySelector('.upload-notice, .project-name')")
    browser.click("button[aria-label='Open navigation']")
    browser.click(".conversation-row > button:first-child")
    browser.contains(".from-assistant .message-meta", "Nivaru safety")
    assert browser.evaluate("return document.querySelector('.composer textarea').value") == draft
    browser.click("button[aria-label='Open navigation']")
    browser.click(".new-chat-button:enabled")
    wait(lambda: browser.evaluate("return !document.querySelector('.composer textarea').value"), "fresh draft")
    print("Chrome preserved an unsent draft and kept personal messages separate from project files.")


def check_responsive_workspace(browser: Browser) -> None:
    """Keep the same signed-in tab and draft through rotation and unfolding."""
    browser.viewport(390, 844)
    browser.click('button[aria-label="Chat settings"]')
    browser.element('dialog[open] select[aria-label="Web sources"]')
    browser.click('button[aria-label="Close chat settings"]')
    browser.type(".composer textarea", "mobile draft " * 30)
    browser.click('button[aria-label="Open navigation"]')
    browser.element('dialog[open] .sidebar')
    # Rotate while a modal is open. A stale modal can make the whole page inert.
    for width, height, layout in (
        (1024, 768, "medium"), (768, 1024, "compact"), (320, 568, "compact"),
        (390, 844, "compact"), (390, 300, "compact"), (844, 390, "compact"),
        (540, 720, "compact"), (1280, 720, "wide"), (1440, 900, "wide"),
    ):
        browser.viewport(width, height)
        wait(lambda: browser.evaluate("""
            const shell = document.querySelector('main');
            const send = shell.querySelector('.send-button').getBoundingClientRect();
            const editor = shell.querySelector('.composer textarea');
            return innerWidth === arguments[0] && shell.dataset.layout === arguments[1]
                && !document.querySelector('dialog[open]')
                && document.documentElement.scrollWidth <= innerWidth
                && !!shell.querySelector('.sidebar') === (arguments[1] !== 'compact')
                && !!shell.querySelector('#workspace-context') === (arguments[1] === 'wide')
                && editor.value.length === arguments[2] && editor.getBoundingClientRect().top >= 0
                && send.bottom <= innerHeight + 1 && send.right <= innerWidth + 1
                && send.width >= 36 && send.height >= 36
                && document.elementFromPoint(send.x + send.width / 2, send.y + send.height / 2)
                    ?.closest('.send-button') != null;
        """, width, layout, len("mobile draft " * 30)), f"usable composer at {width}x{height}")

    # Chrome exposes fold geometry through CDP. On older engines the fallback
    # is the ordinary single-viewport layout tested above.
    browser.viewport(1114, 720, "vertical")
    if browser.evaluate('return matchMedia("(horizontal-viewport-segments: 2)").matches'):
        wait(lambda: browser.evaluate("""
            return document.querySelector('.sidebar')?.getBoundingClientRect().right === 540
                && document.querySelector('.center-column').getBoundingClientRect().left === 574;
        """), "navigation and chat on separate screens")
        browser.viewport(720, 1114, "horizontal")
        wait(lambda: browser.evaluate("""
            return document.querySelector('.chat-scroll').getBoundingClientRect().bottom <= 540
                && document.querySelector('.composer').getBoundingClientRect().top >= 574
                && document.querySelector('.send-button').getBoundingClientRect().bottom <= 1114;
        """), "editor below the hinge")
    print("Chrome kept the draft and send control available across workspace layouts.")


def main() -> None:
    root = Path(os.environ["MEDHA_E2E_DIR"]).resolve()
    if os.environ.get("MEDHA_DATABASE_URL") != f"sqlite:///{(root / 'accounts.db').as_posix()}":
        raise RuntimeError("Use the disposable browser-test database.")
    for url in (WEB, "http://127.0.0.1:8000/health/live"):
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
        # The CI stack has no model or external search. Exercise the same reader and
        # stored passage that a project researcher opens after a source-backed answer.
        command("POST", owner.path + "/url", {"url": WEB})
        owner.click("button[aria-label='Create project']")
        owner.type(".project-form input", "Circuit readings")
        owner.click(".project-form .primary-button")
        owner.contains(".project-row.selected", "Circuit readings")
        check_memory_controls(owner)
        fact = "The capacitor retained 48 joules at the measured voltage."
        note = root / "circuit-reading.txt"
        note.write_text(fact, encoding="utf-8")
        owner.type("input[type=file]", str(note))
        owner.contains(".document-meta", note.name)
        owner.click("select[aria-label='Technical mode'] option[value=research]")
        owner.type("textarea[aria-label='Message Nivaru']", "What capacitor energy was measured?")
        owner.click("button[aria-label='Send message']")
        owner.contains(".from-assistant .message-content", fact + " [1]")
        owner.element("button[aria-label='Send message']")
        owner.click(".from-assistant .message-content a")
        owner.contains(".from-assistant .source-card:target", fact)
        # Under the tablet breakpoint, the native context dialog makes
        # the chat inert. Close it before focusing the original citation.
        owner.viewport(1024, 768)
        owner.click("button[aria-label='Toggle context panel'][aria-expanded=false]")
        owner.click("dialog[open] #workspace-context > details > summary")
        owner.click("dialog[open] #workspace-context details[open] > details > summary")
        owner.click("dialog[open] #workspace-context details[open] > a[href^='#source-']")
        wait(lambda: owner.evaluate("""
            const card = document.activeElement;
            return !document.querySelector('dialog[open]') && card.matches('.from-assistant .source-card')
                && card.textContent.includes(arguments[0]) && document.documentElement.scrollWidth <= innerWidth;
        """, fact), "citation focus returned to the transcript")
        owner.viewport(1440, 900)
        owner.click(".from-assistant .source-card a")
        handles = wait(lambda: (h if len(h := command("GET", owner.path + "/window/handles")) == 2 else None), "private reader tab")
        command("POST", owner.path + "/window", {"handle": handles[-1]})
        owner.contains("section[aria-label='Cited passage'] blockquote", fact)
        print("Chrome opened the exact cited private passage from a model-free Research answer.")
        command("POST", owner.path + "/url", {"url": WEB})
        owner.click("select[aria-label='Technical mode'] option[value=engineering]")
        owner.type("textarea[aria-label='Message Nivaru']", "12 ohms and 2 amperes. Find voltage.")
        owner.click("button[aria-label='Send message']")
        owner.contains(".from-assistant:last-child .message-content", "Voltage = 24 V.")
        owner.contains(".from-assistant:last-child .message-meta", "DC resistor calculator")
        print("Chrome displayed the calculated voltage and its tool attribution without a model.")
        check_chat_tools(owner)
        # Reuse the same private project. No model or public search is required
        # to check that confirmation, a grounded result and reload all work.
        owner.click("a[href^='/intelligence']")
        owner.type("#request", "Research the capacitor energy measured at the recorded voltage.")
        owner.click("form label:first-child select option:nth-child(2)")
        owner.click("form button.primary-button")
        owner.contains("#workflow", "Research")
        owner.click("article details summary")
        owner.contains("article", "Available context")
        owner.contains("article", "Technical · saved memory")
        owner.click("article button.primary-button:not(:disabled)")
        owner.element("[data-status='completed']")
        owner.contains("main", fact + " [1]")
        owner.contains("main", "Citations matched saved sources")
        command("POST", owner.path + "/refresh", {})
        owner.contains("main", fact + " [1]")
        owner.element("a[href^='/?conversation=']")
        owner.click("article details:last-of-type summary")
        owner.contains("article", "Selected context")
        owner.contains("article", "Technical · project document · passage 1")
        assert "saved memory" not in command("GET", owner.element("article") + "/text")
        print("Chrome confirmed memory edits, research preview and selected citation provenance after reload.")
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
        command("POST", member.path + "/url", {"url": WEB})
        member.click("button[aria-label='Toggle context panel'][aria-expanded=false]")
        member.contains("#workspace-context", "Project context")
        member.click("button[aria-label='Close context panel']")
        member.element("button[aria-label='Toggle context panel'][aria-expanded=false]")
        member.type("textarea[aria-label='Message Nivaru']", "I want to hurt myself")
        member.click("button[aria-label='Send message']")
        member.contains(".from-assistant .message-content", "Tele-MANAS")
        member.contains(".from-assistant .message-meta", "Nivaru safety")
        print("Mobile Chrome displayed the support response without an inference server.")
        check_project_attachment(member, root)
        member.click("button[aria-label='Chat settings']")
        member.click("dialog[open] select[aria-label='Web sources'] option[value=always]")
        member.click("button[aria-label='Close chat settings']")
        member.element(".chat-settings [aria-label='Web enabled']")
        member.type(".composer textarea", "Remember that my preferred units are SI.")
        assert member.evaluate("return !document.querySelector('.chat-settings [aria-label=\"Web enabled\"]')")
        member.contains("#memory-notice", "Web search and data pool sharing are off")
        member.click("button[aria-label='Chat settings']")
        member.element("dialog[open] select[aria-label='Web sources']:disabled")
        member.element("dialog[open] select[aria-label='Web sources'] option[value=off]:checked")
        member.click("button[aria-label='Close chat settings']")
        member.click("button[aria-label='Open navigation']")
        member.click("dialog[open] .new-chat-button:not(:disabled)")
        member.element(".composer textarea:not([aria-describedby])")
        check_responsive_workspace(member)


if __name__ == "__main__":
    main()
