"""Copied into a fresh private sandbox by the verifier, never run by the API."""
import sys

# The sandbox launch helper temporarily prepends /workspace so normal candidate
# apps can import local modules. This independent observer must import trusted
# libraries before starting the application as an unprivileged child process.
sys.path[:] = [part for part in sys.path if part and not part.startswith("/workspace")]

import hashlib  # noqa: E402
import http.client  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from html.parser import HTMLParser  # noqa: E402
from pathlib import Path  # noqa: E402


FULL_STACK = False  # Replaced only by the builder for the reviewed client profile.


class PageTitle(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_title = False
        self.has_title = False
        self.client = False

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self.in_title = True
        if tag == "script" and dict(attrs).get("type") == "module" and dict(attrs).get("src") == "/client.js":
            self.client = True

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False

    def handle_data(self, data):
        if self.in_title and data.strip():
            self.has_title = True


def probe_page():
    client = http.client.HTTPConnection("127.0.0.1", 8080, timeout=1)
    try:
        client.request("GET", "/")
        response = client.getresponse()
        media = response.getheader("Content-Type", "").split(";")[0].strip().lower()
        if response.status != 200 or media != "text/html":
            return False
        page = PageTitle()
        page.feed(response.read(65_536).decode(errors="replace"))
        return page.has_title and (not FULL_STACK or page.client)
    finally:
        client.close()


def fetch(path, media_types, limit):
    client = http.client.HTTPConnection("127.0.0.1", 8080, timeout=1)
    try:
        client.request("GET", path)
        response = client.getresponse()
        media = response.getheader("Content-Type", "").split(";")[0].strip().lower()
        data = response.read(limit + 1)
        if response.status != 200 or media not in media_types or not 0 < len(data) <= limit:
            raise ValueError("bad_response")
        return data
    finally:
        client.close()


def main():
    paths = sorted(str(path) for path in Path("/workspace").rglob("*.py") if path.name != "medha_factory_smoke.py")
    scan = subprocess.run(["/usr/local/bin/ruff", "check", "--isolated", "--no-cache", "--ignore-noqa",
                           "--select", "S102,S307,S501,S506,S602,S608,S701", "--", *paths],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=12, check=False)
    if scan.returncode:
        return 41
    started = time.monotonic()
    server = subprocess.Popen([sys.executable, "-I", "-S", "-B", "/opt/medha/launch.py", "server.py"],
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              close_fds=True)
    try:
        while time.monotonic() - started < 8 and server.poll() is None:
            try:
                if probe_page():
                    record = {"observed_http": 200, "startup_ms": round((time.monotonic() - started) * 1000)}
                    if FULL_STACK:
                        body = fetch("/client.js", {"application/javascript", "text/javascript"}, 512_000)
                        record["asset_sha256"] = hashlib.sha256(body).hexdigest()
                        api = json.loads(fetch("/api/health", {"application/json"}, 4096))
                        if not isinstance(api, dict) or api.get("ok") is not True:
                            return 43
                        record["api_status"] = 200
                    print(json.dumps(record))
                    return 0
            except (OSError, ValueError, http.client.HTTPException):
                pass
            time.sleep(0.075)
        return 42
    finally:
        if server.poll() is None:
            server.terminate()
        try:
            server.wait(timeout=1)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=1)


if __name__ == "__main__":
    raise SystemExit(main())
