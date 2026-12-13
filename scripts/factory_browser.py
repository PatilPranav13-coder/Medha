"""CI browser acceptance for two reviewed, hash-pinned examples. Never serve arbitrary jobs."""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import re
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

from app.factory.profiles.registry import PYTHON
from app.sandbox.runner import DockerRunner, SandboxLimits, container_name
from scripts.browser_signup import Browser, command, wait
from scripts import tourism_browser

# Only the byte-identical, independently reviewed test fixture can reach Chrome.
REVIEWED = "462e2f6afeeb9d4f862ae19e6231f404584b2f1dafd6bc846eca831e16af500d"
ROUTES = re.compile(r"/(?:client\.js|register|login|logout|(?:tasks|projects)(?:/[0-9]{1,18})?)?\Z")
# A fixed disposable client in the existing offline namespace. All request data
# is passed as JSON via stdin, never interpolated into a command or script.
CLIENT = """
import http.client
import json
import sys
method, path, cookie, body = json.load(sys.stdin)
conn = http.client.HTTPConnection("127.0.0.1", 8080, timeout=3)
conn.request(method, path, body.encode() if body else None, {"Content-Type": "application/json", "Cookie": cookie})
r = conn.getresponse()
print(json.dumps([r.status, r.getheader("Content-Type"), r.getheader("Set-Cookie"), r.read(32768).decode()]))
"""


def reviewed_files(data: bytes, *, tourism: bool = False) -> dict[str, str]:
    expected = tourism_browser.REVIEWED if tourism else REVIEWED
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Unreviewed browser fixture.")
    with ZipFile(io.BytesIO(data)) as archive:
        return {name: archive.read(name).decode() for name in archive.namelist()}


def bridge(runner, job, loop, config, *, tourism: bool = False):
    routes = tourism_browser.ROUTES if tourism else ROUTES

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def relay(self):
            if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}" or not routes.fullmatch(self.path):
                return self.send_error(404)
            if tourism and self.command != "GET":
                return self.send_error(405)
            origin = self.headers.get("Origin")
            if origin and origin != "http://" + self.headers["Host"]:
                return self.send_error(403)
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 <= length <= 4096:
                return self.send_error(413)
            data = [self.command, self.path, self.headers.get("Cookie", ""), self.rfile.read(length).decode()]
            call = runner._call(["exec", "--interactive", container_name(job), "/usr/local/bin/python",
                                 "-I", "-S", "-B", "-c", CLIENT], runner._environment(config),
                                payload=json.dumps(data).encode(), timeout=5, max_bytes=65536)
            response = asyncio.run_coroutine_threadsafe(call, loop).result(timeout=7)
            if response.code or response.error:
                return self.send_error(503)
            status, media, cookie, text = json.loads(response.stdout)
            body = text.encode()
            self.send_response(status)
            self.send_header("Content-Type", media)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'unsafe-inline'; object-src 'none'")
            self.send_header("Content-Length", str(len(body)))
            if cookie:
                self.send_header("Set-Cookie", cookie)
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = do_PUT = do_DELETE = relay

    return Handler


def exercise(handler, tourism_root: Path | None = None) -> list[str]:
    from urllib.request import urlopen

    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/"

            def ready():
                with urlopen(url, timeout=6) as response:
                    return response.status == 200

            wait(ready, "isolated application startup")
            with Browser() as browser:
                def script(code):
                    return command("POST", browser.path + "/execute/sync", {"script": code, "args": []})

                def login(mode):
                    browser.type("#username", "board-owner")
                    browser.type("#password", "example-only-passphrase")
                    browser.click(f'button[value="{mode}"]')
                    browser.contains("#dashboard", "My tasks")

                command("POST", browser.path + "/url", {"url": url})
                if tourism_root is not None:
                    return tourism_browser.exercise(browser, tourism_root)
                login("register")
                browser.type("#projectName", "Engineering")
                browser.click("#createProject")
                wait(lambda: script("return document.querySelector('#project').value !== ''"), "project creation")
                browser.type("#title", "Draft report")
                script("document.querySelector('#due').value = '2028-04-15';")
                browser.click("#save")
                browser.contains("#tasks", "Draft report")
                browser.contains("#tasks", "Engineering")
                browser.type("#projectName", "Flight design")
                browser.click("#renameProject")
                browser.contains("#tasks", "Flight design")
                browser.click("#deleteProject")
                browser.contains("#message", "Move the tasks")
                browser.click("#tasks button:first-of-type")
                script("document.querySelector('#title').value = 'Final report';")
                browser.click("#save")
                browser.contains("#tasks", "Final report")
                command("POST", browser.path + "/refresh", {})
                browser.contains("#tasks", "Final report")
                browser.contains("#tasks", "Flight design")
                browser.type("#projectName", "Writing")
                browser.click("#createProject")
                wait(lambda: script("return !document.querySelector('#tasks li')"), "project filter")
                browser.click("#filter option:nth-child(2)")
                browser.contains("#tasks", "Final report")
                browser.click("#logout")
                browser.contains("#account", "Register")
                login("login")
                browser.contains("#tasks", "Final report")
                browser.contains("#tasks", "Flight design")
                browser.click("#tasks button:last-of-type")
                wait(lambda: script("return !document.querySelector('#tasks li')"), "task deletion")
                browser.click("#filter option:nth-child(2)")
                wait(lambda: script("return !document.querySelector('#deleteProject').disabled"), "select project")
                browser.click("#deleteProject")
                wait(lambda: script("return document.querySelector('#filter').options.length === 2"), "project removal")
                return ["register", "create project", "assign task", "rename project", "protect nonempty project",
                        "edit task", "reload", "filter projects", "logout", "login", "delete task", "delete project"]
        finally:
            server.shutdown()
            worker.join(3)


async def run_case(*, tourism: bool) -> None:
    root = Path(os.environ["MEDHA_FACTORY_DEMO_OUT"]) / ("tourism" if tourism else "debugging")
    files = reviewed_files((root / "web-build.zip").read_bytes(), tourism=tourism)
    job = uuid4().hex
    runner = DockerRunner()
    pin = PYTHON.image_id()
    if not await runner.available("python", image_id=pin):
        raise RuntimeError("Missing pinned Python worker.")
    with tempfile.TemporaryDirectory() as config:
        task = asyncio.create_task(runner.run("python", files, ["python", "server.py"],
                                   SandboxLimits(timeout_seconds=90), discard_changes=True, job_id=job, image_id=pin))
        try:
            handler = bridge(runner, job, asyncio.get_running_loop(), config, tourism=tourism)
            steps = await asyncio.to_thread(exercise, handler, root if tourism else None)
            if task.done():
                raise RuntimeError("Application stopped during browser acceptance.")
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await runner.cancel(job)
    record = {"version": 1, "browser": "Chrome", "inference": "recorded", "execution": "isolated Docker",
              "artifact_sha256": tourism_browser.REVIEWED if tourism else REVIEWED, "passed": steps}
    if tourism:
        record["inference"] = "trained feature planner and recorded specialist responses"
    (root / "browser.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))


async def main() -> None:
    await run_case(tourism=False)
    await run_case(tourism=True)


if __name__ == "__main__":
    asyncio.run(main())
