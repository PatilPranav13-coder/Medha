"""A reviewed application template with data-only personalization."""
from __future__ import annotations

import html
import json

TEMPLATE_ID = "experiment-tracker-v1"
FEATURES = (
    "Create, edit, and delete experiment records",
    "Record hypotheses, status, notes, and results",
    "Persist records in a local SQLite database",
    "Export records as JSON",
    "Run offline API tests and package a Docker image",
)

APP = '''from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from store import ExperimentStore

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "project.json").read_text(encoding="utf-8"))


class ExperimentInput(BaseModel):
    title: str = Field(min_length=1, max_length=180)
    hypothesis: str = Field(default="", max_length=10000)
    status: Literal["planned", "running", "completed", "inconclusive"] = "planned"
    notes: str = Field(default="", max_length=10000)
    result: str = Field(default="", max_length=10000)

    @field_validator("title")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("A title is required.")
        return value.strip()


def create_app(database: Path | None = None) -> FastAPI:
    store = ExperimentStore(database or Path(os.getenv("TRACKER_DATA_DIR", str(ROOT / "data"))) / "experiments.sqlite3")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        store.initialize()
        yield

    app = FastAPI(title=CONFIG["name"], lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")

    @app.middleware("http")
    async def same_origin_mutations(request: Request, call_next):
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            if origin:
                parsed = urlsplit(origin)
                if (parsed.scheme, parsed.netloc) != (request.url.scheme, request.url.netloc):
                    return JSONResponse({"detail": "Cross-origin writes are disabled."}, status_code=403)
            elif request.headers.get("sec-fetch-site") == "cross-site":
                return JSONResponse({"detail": "Cross-site writes are disabled."}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
        return response

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(ROOT / "web" / "index.html")

    @app.get("/api/health")
    def health():
        return {"status": "ok", "application": CONFIG["name"]}

    @app.get("/api/experiments")
    def experiments():
        return store.list()

    @app.post("/api/experiments", status_code=201)
    def create(body: ExperimentInput):
        return store.create(body.model_dump())

    @app.patch("/api/experiments/{experiment_id}")
    def update(experiment_id: str, body: ExperimentInput):
        record = store.update(experiment_id, body.model_dump())
        if record is None:
            raise HTTPException(404, "Experiment not found.")
        return record

    @app.delete("/api/experiments/{experiment_id}", status_code=204)
    def delete(experiment_id: str):
        if not store.delete(experiment_id):
            raise HTTPException(404, "Experiment not found.")

    @app.get("/api/export")
    def export():
        return JSONResponse({"schema_version": 1, "application": CONFIG["name"], "experiments": store.list()},
                            headers={"Content-Disposition": "attachment; filename=experiments.json"})

    return app


app = create_app()
'''

STORE = '''from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


class ExperimentStore:
    def __init__(self, path: Path):
        self.path = Path(path)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS experiments (
                id TEXT PRIMARY KEY, title TEXT NOT NULL, hypothesis TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('planned','running','completed','inconclusive')),
                notes TEXT NOT NULL, result TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            )""")

    def list(self):
        with self.connection() as db:
            return [dict(row) for row in db.execute("SELECT * FROM experiments ORDER BY created_at DESC")]

    def create(self, fields):
        now = datetime.now(timezone.utc).isoformat()
        record = {"id": str(uuid.uuid4()), **fields, "created_at": now, "updated_at": now}
        with self.connection() as db:
            db.execute("INSERT INTO experiments VALUES (:id, :title, :hypothesis, :status, :notes, :result, :created_at, :updated_at)", record)
        return record

    def update(self, experiment_id, fields):
        values = {**fields, "id": experiment_id, "updated_at": datetime.now(timezone.utc).isoformat()}
        with self.connection() as db:
            result = db.execute("UPDATE experiments SET title=:title, hypothesis=:hypothesis, status=:status, notes=:notes, result=:result, updated_at=:updated_at WHERE id=:id", values)
            if not result.rowcount:
                return None
            return dict(db.execute("SELECT * FROM experiments WHERE id=?", (experiment_id,)).fetchone())

    def delete(self, experiment_id):
        with self.connection() as db:
            return bool(db.execute("DELETE FROM experiments WHERE id=?", (experiment_id,)).rowcount)
'''

HTML = '''<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title><link rel="stylesheet" href="/static/styles.css"></head>
<body>
<header><div class="mark">M</div><div><span class="eyebrow">RESEARCH NOTEBOOK</span><h1>__TITLE__</h1></div><a class="export" href="/api/export" download>Export records ↗</a></header>
<main><section class="intro"><div><span class="eyebrow">FROM QUESTION TO EVIDENCE</span><h2>Make every experiment<br>worth repeating.</h2><p>Capture a hypothesis, record what happened, and keep your next step in view.</p></div><div class="metric"><strong id="count">0</strong><span>recorded experiments</span></div></section>
<div id="notice" role="status" aria-live="polite"></div>
<div class="workspace"><section class="panel"><h3>Plan an experiment</h3><p class="muted">A record of work. Adding a record does not run an experiment.</p>
<form id="create-form"><label>Title<input name="title" required maxlength="180" placeholder="What are you investigating?"></label>
<label>Hypothesis<textarea name="hypothesis" maxlength="10000" placeholder="If … then … because …" rows="4"></textarea></label>
<label>Initial notes<textarea name="notes" maxlength="10000" placeholder="Variables, controls, measurements…" rows="3"></textarea></label>
<button type="submit">Create experiment</button></form></section>
<section class="records"><div class="section-heading"><h3>Your experiment log</h3><label class="filter-label">Show<select id="status-filter"><option value="all">All statuses</option><option>planned</option><option>running</option><option>completed</option><option>inconclusive</option></select></label></div>
<div id="experiments"><div class="empty"><span class="eyebrow">A CLEAR START</span><h3>Your first question belongs here.</h3><p>Plan an experiment to start building a reproducible notebook.</p></div></div></section></div></main>
<footer>Personal local workspace · Store observations honestly · Review results before drawing conclusions</footer>
<script src="/static/app.js" defer></script></body></html>
'''

CSS = '''*{box-sizing:border-box}body{margin:0;background:#10151e;color:#edf1f7;font:15px/1.6 system-ui,sans-serif}header,main,footer{width:min(1180px,94%);margin:auto}header{display:flex;align-items:center;gap:14px;padding:28px 0;border-bottom:1px solid #2a3241}.mark{display:grid;place-items:center;width:44px;height:44px;background:#b8c9ff;color:#172035;border-radius:13px;font:700 25px Georgia}.eyebrow{font-size:10px;font-weight:700;letter-spacing:.17em;color:#9cadd2}h1{font-size:18px;margin:1px 0}h2{font:400 clamp(30px,4vw,48px)/1.12 Georgia,serif;margin:15px 0}h3{font-size:17px;margin:0 0 8px}p{color:#a2afc5}header a{margin-left:auto;color:#c4d2ff;text-decoration:none;border:1px solid #354059;border-radius:8px;padding:8px 15px}.intro{display:flex;align-items:center;justify-content:space-between;gap:30px;padding:55px 0 40px}.intro p{max-width:520px}.metric{display:grid;padding:20px 32px;border-left:1px solid #354059}.metric strong{font:400 60px Georgia;color:#d6e1ff}.metric span{color:#9cadd2;font-size:12px}.workspace{display:grid;grid-template-columns:340px 1fr;gap:25px}.panel,.record{border:1px solid #303a4d;border-radius:14px;background:#171e2b;padding:23px}.panel{align-self:start}.muted{font-size:12px;color:#9caac0}.section-heading{display:flex;align-items:center;justify-content:space-between;gap:15px;margin-bottom:18px}label{display:grid;gap:7px;font-size:12px;color:#bac7dc;margin:15px 0}input,textarea,select{font:inherit;width:100%;padding:11px;background:#111722;border:1px solid #374156;border-radius:7px;color:#e5ecf8}textarea{resize:vertical;line-height:1.55}input:focus,textarea:focus,select:focus{outline:2px solid #91adff;outline-offset:2px}button{font:600 12px system-ui;cursor:pointer;border:0;border-radius:7px;background:#afc3ff;color:#172138;padding:11px 17px}button:disabled{opacity:.5;cursor:wait}form>button{width:100%;margin-top:8px}.filter-label{display:flex;align-items:center;margin:0}.filter-label select{width:auto}.record{margin-bottom:12px}.record-top{display:flex;justify-content:space-between;gap:16px}.record-top select{width:auto;font-size:11px}.record p{white-space:pre-wrap;overflow-wrap:anywhere}.record .actions{display:flex;justify-content:space-between;align-items:center;gap:12px}.record small{color:#91a0b9}.danger{background:transparent;border:1px solid #67414d;color:#f0a8b8}.empty{border:1px dashed #3a4963;border-radius:14px;padding:44px 25px;text-align:center}.empty h3{font:400 24px Georgia;margin-top:12px}#notice:not(:empty){border:1px solid #66759b;background:#202b40;padding:12px 17px;margin-bottom:20px;border-radius:8px}footer{font-size:11px;color:#8896ae;border-top:1px solid #2a3241;margin-top:45px;padding:24px 0}@media(max-width:800px){.workspace{grid-template-columns:1fr}.intro{padding-top:30px}.metric{display:none}header{flex-wrap:wrap}header a{padding:6px 10px}.record-top{flex-direction:column}.section-heading{align-items:start}}
'''

JAVASCRIPT = '''"use strict";
const notice = document.getElementById("notice");
const holder = document.getElementById("experiments");
let experiments = [];
const statuses = ["planned", "running", "completed", "inconclusive"];
async function request(path, options = {}) {
  const response = await fetch(path, {...options, headers: {"Content-Type": "application/json"}});
  if (!response.ok) { const error = await response.json().catch(() => ({})); throw new Error(typeof error.detail === "string" ? error.detail : "Please check the form and try again."); }
  return response.status === 204 ? null : response.json();
}
function element(tag, text, className) { const node = document.createElement(tag); if (text) node.textContent = text; if (className) node.className = className; return node; }
function field(label, value) { const wrapper = element("label", label); const input = element("textarea"); input.rows = 2; input.maxLength = 10000; input.value = value; wrapper.append(input); return [wrapper, input]; }
function render() {
  document.getElementById("count").textContent = experiments.length;
  const filter = document.getElementById("status-filter").value;
  const visible = experiments.filter(item => filter === "all" || item.status === filter);
  holder.replaceChildren();
  if (!visible.length) { const empty = element("div", null, "empty"); empty.append(element("h3", "No experiments in this view."), element("p", "Create a record or choose another status.")); holder.append(empty); }
  for (const item of visible) {
    const card = element("article", null, "record"); const top = element("div", null, "record-top");
    const status = element("select"); status.setAttribute("aria-label", "Status for " + item.title);
    statuses.forEach(value => { const option = element("option", value); option.value = value; status.append(option); }); status.value = item.status;
    top.append(element("h3", item.title), status); card.append(top, element("p", item.hypothesis || "No hypothesis recorded."));
    const [notesLabel, notes] = field("Notes / method", item.notes); const [resultLabel, result] = field("Observed result", item.result); card.append(notesLabel, resultLabel);
    const actions = element("div", null, "actions"); const save = element("button", "Save observations"); const remove = element("button", "Delete", "danger");
    save.addEventListener("click", async () => { save.disabled = true; try { await request("/api/experiments/" + item.id, {method: "PATCH", body: JSON.stringify({...item, status: status.value, notes: notes.value, result: result.value})}); await load(); notice.textContent = "Observations saved."; } catch (error) { notice.textContent = error.message; } finally { save.disabled = false; } });
    remove.addEventListener("click", async () => { if (!confirm("Delete this experiment record?")) return; remove.disabled = true; try { await request("/api/experiments/" + item.id, {method: "DELETE"}); await load(); notice.textContent = "Record deleted."; } catch (error) { notice.textContent = error.message; } finally { remove.disabled = false; } });
    actions.append(save, remove); card.append(actions, element("small", "Updated " + new Date(item.updated_at).toLocaleString())); holder.append(card);
  }
}
async function load() { experiments = await request("/api/experiments"); render(); }
document.getElementById("status-filter").addEventListener("change", render);
document.getElementById("create-form").addEventListener("submit", async event => {
  event.preventDefault(); const form = event.currentTarget; const button = form.querySelector("button"); const data = new FormData(form); button.disabled = true; notice.textContent = "";
  try { await request("/api/experiments", {method: "POST", body: JSON.stringify({title: data.get("title"), hypothesis: data.get("hypothesis"), notes: data.get("notes")})}); form.reset(); await load(); notice.textContent = "Experiment planned. No computation or physical experiment has been run."; } catch (error) { notice.textContent = error.message; } finally { button.disabled = false; }
});
load().catch(error => { notice.textContent = error.message; });
'''

TESTS = '''import tempfile
import unittest
from pathlib import Path
from fastapi.testclient import TestClient
from app import create_app


class TrackerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "test.sqlite3"
        self.client = TestClient(create_app(self.path))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def test_create_update_export_delete(self):
        created = self.client.post("/api/experiments", json={"title": "Control sample", "hypothesis": "A is stable"})
        self.assertEqual(created.status_code, 201)
        item = created.json()
        self.assertEqual(item["status"], "planned")
        changed = self.client.patch("/api/experiments/" + item["id"], json={**item, "status": "completed", "result": "Observed 10 units"})
        self.assertEqual(changed.status_code, 200)
        self.assertEqual(self.client.get("/api/export").json()["experiments"][0]["result"], "Observed 10 units")
        self.assertEqual(self.client.delete("/api/experiments/" + item["id"]).status_code, 204)
        self.assertEqual(self.client.get("/api/experiments").json(), [])

    def test_records_persist_and_sql_is_parameterized(self):
        title = "'; DROP TABLE experiments; --"
        self.client.post("/api/experiments", json={"title": title})
        with TestClient(create_app(self.path)) as reopened:
            self.assertEqual(reopened.get("/api/experiments").json()[0]["title"], title)

    def test_validation_missing_record_and_origin(self):
        for value in ({"title": "   "}, {"title": "x", "status": "certified"}):
            self.assertEqual(self.client.post("/api/experiments", json=value).status_code, 422)
        self.assertEqual(self.client.patch("/api/experiments/missing", json={"title": "x"}).status_code, 404)
        self.assertEqual(self.client.post("/api/experiments", json={"title": "x"}, headers={"Origin": "https://outside.invalid"}).status_code, 403)


if __name__ == "__main__":
    unittest.main()
'''


def experiment_tracker(name: str, brief: str) -> dict[str, str]:
    """Personalize configuration and HTML text, never interpolate into code."""
    config = {"name": name, "brief": brief, "template": TEMPLATE_ID,
              "generation_method": "reviewed_template", "implemented_features": list(FEATURES)}
    return {
        "app.py": APP,
        "store.py": STORE,
        "project.json": json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        "web/index.html": HTML.replace("__TITLE__", html.escape(name)),
        "web/styles.css": CSS,
        "web/app.js": JAVASCRIPT,
        "tests/test_app.py": TESTS,
        "requirements.txt": "fastapi==0.165.0\nuvicorn==0.55.0\n",
        "requirements-dev.txt": "-r requirements.txt\nhttpx==0.29.0\n",
        ".gitignore": ".venv/\n__pycache__/\ndata/\n*.sqlite3*\n.env\n",
        ".dockerignore": ".venv\n__pycache__\ndata\n.git\n.env\n",
        "Dockerfile": "FROM python:3.11.18-slim-bookworm\nWORKDIR /app\nCOPY requirements.txt .\nRUN pip install --no-cache-dir -r requirements.txt\nCOPY . .\nRUN useradd --uid 10001 --create-home tracker && mkdir -p /data && chown tracker:tracker /data\nENV TRACKER_DATA_DIR=/data PYTHONDONTWRITEBYTECODE=1\nUSER 10001:10001\nEXPOSE 8000\nCMD [\"uvicorn\", \"app:app\", \"--host\", \"0.0.0.0\", \"--port\", \"8000\"]\n",
        "README.md": """# Experiment Tracker

A local personal experiment notebook generated from Nivaru's reviewed experiment-tracker template.
The requested name and brief are recorded in `project.json`. Arbitrary features in the brief
are requirements to review; the template implements experiment CRUD, hypotheses, status,
notes/results, SQLite persistence, and JSON export. It does not run experiments or AI models.

## Run locally (Python 3.11+)

```sh
python -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python -m uvicorn app:app --host 127.0.0.1 --port 9000
```

Open http://127.0.0.1:9000. Records persist in `data/experiments.sqlite3`.
Set `TRACKER_DATA_DIR` to choose another private directory. This personal application
has no account system; keep it bound to loopback. Add authentication, backups, and a
security review before exposing it to other people. To back it up, stop the application
and copy the data directory, including SQLite's sidecar files.

## Container

After reviewing the source and dependencies:

```sh
docker build -t experiment-tracker .
docker run --rm --cpus=1 --memory=256m --pids-limit=64 --read-only --tmpfs /tmp -p 127.0.0.1:9000:8000 -v tracker-data:/data experiment-tracker
```

Building installs the pinned packages from the package registry. No dependency installation
or code execution occurred in the Nivaru API. The Studio preview shows static HTML/CSS;
the exported app runs its JavaScript and backend when you launch it yourself.

## Verification and changes

The included tests cover CRUD, persistence, validation, cross-origin write rejection,
and parameterized SQL. Run them again after editing. A source ZIP is not a record that
your edited version passed tests. `medha-manifest.json` records the exported source hashes
and the Studio revision. No credentials, private Nivaru data, or model weights are included.
""",
    }
