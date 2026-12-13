"""Independent Chrome checks for the single reviewed Test A distribution."""
from __future__ import annotations

import base64
from pathlib import Path
import re

from scripts.browser_signup import Browser, command, wait

REVIEWED = "09c1dfd4593f8bf6857f3fbd8a5b81e141ee261c7dee2977572c4c3c044b3225"
ROUTES = re.compile(r"/(?:client\.js|api/(?:places|health|unknown))?\Z")


def exercise(browser: Browser, root: Path) -> list[str]:
    def evaluate(source: str):
        return command("POST", browser.path + "/execute/sync", {"script": source, "args": []})

    def names():
        return evaluate("return Array.from(document.querySelectorAll('#places strong'), el => el.textContent)")

    browser.contains("#status", "6 places")
    expected = ["Munnar", "Fort Kochi", "Hampi", "Gokarna", "Mahabaleshwar", "Pune"]
    assert names() == expected
    measured = []
    for width in (1280, 375):
        command("POST", browser.path + "/goog/cdp/execute", {
            "cmd": "Emulation.setDeviceMetricsOverride",
            "params": {"width": width, "height": 900, "deviceScaleFactor": 1, "mobile": width == 375},
        })
        wait(lambda: evaluate("return window.innerWidth") == width, "viewport change")
        assert evaluate("return document.documentElement.scrollWidth <= window.innerWidth")
        assert evaluate("return document.querySelector('nav a').getBoundingClientRect().width > 0")
        shot = command("GET", browser.path + "/screenshot")
        (root / f"viewport-{width}.png").write_bytes(base64.b64decode(shot, validate=True))
        browser.click('nav a')
        wait(lambda: evaluate("return location.hash") == "#explore", "guide navigation")
        browser.click("footer a")
        wait(lambda: evaluate("return location.hash") == "#top", "return navigation")
        measured.append(f"navigation and viewport at {width}px")

    browser.type("#query", "Kerala")
    assert names() == ["Munnar", "Fort Kochi"]
    browser.click('[data-kind="Coast"]')
    assert names() == ["Fort Kochi"]
    browser.click("summary")
    browser.contains("details[open] p", "waterfront")
    browser.click('[data-kind="Heritage"]')
    browser.contains("#status", "No places found")
    assert names() == []
    browser.click("#clear")
    assert names() == expected
    statuses = command("POST", browser.path + "/execute/async", {
        "script": """const done = arguments[arguments.length - 1];
            Promise.all(['/api/places', '/api/unknown'].map(async path => {
                const response = await fetch(path);
                const value = await response.json();
                return [response.status, Array.isArray(value) ? value.length : value.error];
            })).then(done).catch(() => done(null));""",
        "args": [],
    })
    assert statuses == [[200, 6], [404, "Unknown resource"]]
    return [*measured, "search", "combined filter", "details", "no matches", "reset", "API success and error"]
