"""End-to-end travel app and repair evaluation. Model outputs are recorded fixtures.

Only the Docker gate may execute the candidate TypeScript or its browser code.
The offline path exercises exactly the same queue with a fake measurement adapter.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from app.db import SessionLocal
from app.factory import engine, model_io, node_build, planning, router, specialists, verification
from app.sandbox.checks import COUNT_FIELDS
from app.sandbox.runner import SandboxResult

from .test_factory_demo import DOCKER_REQUIRED, task
from .test_factory_node import IMAGE_ID

BRIEF = "Build a responsive tourism website with destination navigation, search, category filters and a backend API."
SOURCE = {
    "catalog.ts": """const places = [
  {id:"pune", name:"Pune", kind:"City", highlight:"Explore historic neighbourhoods and gardens."},
  {id:"hampi", name:"Hampi", kind:"Heritage", highlight:"Walk among stone monuments by the river."},
  {id:"alibag", name:"Alibag", kind:"Coast", highlight:"Plan an afternoon along the shoreline."},
  {id:"kochi", name:"Kochi", kind:"Coast", highlight:"Find harbour views and old trading streets."}
];
export function search(query: string, kind: string) {
  const text = query.trim().toLowerCase();
  return places.filter(p => (!kind || p.kind === kind) && p.name.toLowerCase().includes(text));
}
""",
    "server.ts": """import {createServer} from "node:http";
import {readFileSync} from "node:fs";
import {search} from "./catalog";

export const server = createServer((request, response) => {
  const {pathname,searchParams} = new URL(request.url || "/", "http://localhost");
  if (request.method !== "GET") { response.writeHead(405).end(); return; }
  if (pathname === "/") {
    response.writeHead(200,{"Content-Type":"text/html; charset=utf-8"});
    response.end(readFileSync("index.html")); return;
  }
  if (pathname === "/api/health" || pathname === "/api/places") {
    const result = pathname === "/api/health" ? {ok:true} :
        search(searchParams.get("q") || "", searchParams.get("kind") || "");
    response.writeHead(200,{"Content-Type":"application/json"});
    response.end(JSON.stringify(result)); return;
  }
  response.writeHead(404).end();
});
if (require.main === module) server.listen(8080, "127.0.0.1");
""",
    "index.html": """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Field Trips | India</title>
<style>
*{box-sizing:border-box}body{background:#f6f5ed;color:#123f35;font:18px/1.5 system-ui;margin:0 auto;max-width:68rem;padding:5vw}
nav,form{display:flex;align-items:end;flex-wrap:wrap;gap:1rem}nav{justify-content:space-between}
h1{font:clamp(3rem,9vw,7rem)/.95 Georgia;letter-spacing:-.05em;margin:1em 0 .4em;max-width:12ch}
label{flex:1 1 12rem}input,select,button{display:block;font:inherit;width:100%;padding:.7rem;border:1px solid #35715b;background:white;border-radius:.45rem}
button{cursor:pointer;background:#125541;color:white;width:auto}section{display:grid;gap:1rem;grid-template-columns:repeat(auto-fit,minmax(min(100%,15rem),1fr))}
article{border-top:4px solid #c96439;padding:1rem;background:#fff}a{color:inherit}article:target{outline:3px solid #125541}
</style></head><body>
<nav><b>Field Trips / India</b><a href="#explore">Destinations</a></nav>
<h1>Choose a place to wander.</h1>
<form id="explore"><label>Destination<input name="q" placeholder="Try Kochi"></label>
<label>Interest<select name="kind"><option value="">All places</option><option>City</option><option>Coast</option><option>Heritage</option></select></label>
<button data-medha-action>Find places</button></form>
<p role="status" data-medha-result>Search four destinations.</p><section aria-label="Places"></section>
<script>
const view=document.querySelector('section'), summary=document.querySelector('[role=status]');
document.querySelector('form').onsubmit=async event=>{
  event.preventDefault();
  const params=new URLSearchParams(new FormData(event.target));
  try {
    const res=await fetch('/api/places?'+params);
    if(!res.ok) throw Error();
    const results=await res.json();
    view.replaceChildren();
    for(const item of results){
      const card=document.createElement('article'), name=document.createElement('a'), info=document.createElement('p');
      card.id=item.id; name.href='#'+item.id; name.textContent=item.name+' / '+item.kind;
      info.textContent=item.highlight; card.append(name,info); view.append(card);
    }
    summary.textContent=results.length?results.length+' places found.':'No places found. Try a different filter.';
  } catch { view.replaceChildren(); summary.textContent='Search unavailable. Please retry.'; }
};
</script></body></html>""",
    "tests/catalog.test.ts": """import assert from "node:assert/strict";
import test from "node:test";
import {once} from "node:events";
import {server} from "../server";
import {search} from "../catalog";
test("filters are combined, normalized and case-insensitive", () => {
  assert.equal(search("", "Coast").length, 2);
  assert.equal(search("  kOcHi ", "Coast")[0].id,"kochi");
  assert.deepEqual(search("Kochi", "City"), []);
  assert.equal(search("","").length,4);
});
test("the API returns only requested destinations and rejects unknown routes", async () => {
  server.listen(0,"127.0.0.1");
  try {
    await once(server,"listening");
    const address = server.address();
    if (!address || typeof address === "string") throw Error("unavailable");
    const root = "http://127.0.0.1:" + address.port;
    const result = await fetch(root + "/api/places?q=alibag&kind=Coast");
    assert.equal(result.status,200);
    assert.deepEqual(await result.json(), search("alibag","Coast"));
    assert.equal((await fetch(root + "/unknown")).status,404);
  } finally { server.close(); }
});
""",
}
BROKEN = SOURCE["catalog.ts"].replace("const text =", "const text: number =")


class TravelTransport:
    """The first response deliberately contains a type mismatch. Repair requires measured feedback."""

    async def complete(self, payload, messages, _task_type):
        assert "server.ts" in messages[0]["content"]
        usage = {"tokens": 100}
        step = payload.get("task")
        if not step:
            plan = {"prd": BRIEF, "stack": ["TypeScript", "HTML"], "features": ["Search and filter"],
                    "architecture": "GET /api/places filters by q and kind. Local HTML serves the form.",
                    "tasks": [
                        task("search", "backend", "Search four cities by name and kind", ["catalog.ts"]),
                        task("api", "backend", "Implement the HTTP routes", ["server.ts"], ["search"]),
                        task("page", "frontend", "Accessible responsive search form", ["index.html"]),
                        task("test", "qa", "Cover filters and HTTP", ["tests/catalog.test.ts"], ["search", "api", "page"]),
                        task("review", "security", "Check input handling", [], ["search", "api", "page"]),
                    ]}
            if payload["revision"] == 2:
                failure = payload["previous_verification"]["checks"][-1]
                assert failure["name"] == "TypeScript compilation"
                assert failure["error"]["owners"] == ["search"]
                assert "declared type" in failure["error"]["hint"]
                plan["repair_tasks"] = ["search"]
            return plan, usage
        files = {path: SOURCE[path] for path in step["paths"]}
        if step["id"] == "search":
            if payload["revision"] == 1:
                files["catalog.ts"] = BROKEN
            else:
                issue, = payload["feedback"]
                assert issue["category"] == "compilation" and issue["owners"] == ["search"]
                location, = issue["locations"]
                assert location["path"] == "catalog.ts" and location["code"] == 2322
                assert "const text: number" in BROKEN.splitlines()[location["line"] - 1]
                assert payload["workspace"]["catalog.ts"] == BROKEN
        return {"files": files, "summary": step["description"], "issues": []}, usage


class RecordedChecks:
    """No candidate execution. Exercises the API and approval state machine on developer laptops."""

    async def run(self, language, files, command, limits, **kwargs):
        assert language == "node_web" and kwargs["image_id"] == IMAGE_ID
        assert kwargs["discard_changes"]
        if files["catalog.ts"] == BROKEN:
            assert command == ["tests"]
            return SandboxResult(1, resource_use={"image_id": IMAGE_ID}, stdout=json.dumps({"node": "24.22.3", "typescript": "5.9.3",
                "stage": "tests", "compiler_exit": 2, "diagnostic": ["catalog.ts", "8", "9", "TS2322"]}))
        assert all(files[path] == content for path, content in SOURCE.items())
        counts = dict.fromkeys(COUNT_FIELDS, 0)
        counts.update(total=2, passed=2, status="pass")
        return SandboxResult(0, resource_use={"image_id": IMAGE_ID}, stdout=json.dumps({
            "node": "24.22.3", "typescript": "5.9.3", "stage": command[0], "compiler_exit": 0,
            "output_sha256": "e" * 64, "compile_ms": 5, "tests": counts, "startup_ms": 100,
            "api": True, "browser_version": "HeadlessChrome/151.0.0.0",
        }))


def test_travel_app_repair_and_delivery(signed_in, monkeypatch):
    for module in (node_build, verification, router):
        monkeypatch.setattr(module, "settings", replace(module.settings, sandbox_enabled=True, agent_enabled=True))
    if not DOCKER_REQUIRED:
        monkeypatch.setenv("MEDHA_NODE_WEB_IMAGE_ID", IMAGE_ID)
    model = TravelTransport()
    monkeypatch.setattr(model_io, "complete_json", model.complete)
    project = signed_in.post("/api/projects", json={"name": "Travel guide"}).json()
    path = f"/api/projects/{project['id']}/factory"
    created = signed_in.post(path, json={"description": BRIEF, "platforms": ["web"],
                                         "web_runtime": "node_server", "token_budget": 100_000})
    assert created.status_code == 201
    url = path + "/" + created.json()["id"]

    async def check(payload):
        return await verification.verify(payload, runner=None if DOCKER_REQUIRED else RecordedChecks())

    for revision in (1, 2):
        assert asyncio.run(engine.run_once(SessionLocal, planning.plan, specialists.execute, check))
        data = signed_in.get(url).json()
        assert data["revision"] == revision and data["status"] == "awaiting_approval", data["error"]
        assert not asyncio.run(engine.run_once(SessionLocal, planning.plan, specialists.execute, check))
        assert signed_in.post(url + "/control", json={"action": "approve"}).status_code == 200
        for _ in range(9):
            assert asyncio.run(engine.run_once(SessionLocal, planning.plan, specialists.execute, check))
            data = signed_in.get(url).json()
            if data["status"] != "running":
                break
        assert data["status"] == "verifying", data["error"]
        assert asyncio.run(engine.run_once(SessionLocal, planning.plan, specialists.execute, check))
        view = signed_in.get(url).json()
        if revision == 1:
            assert view["status"] == "queued", view["verification"]
            assert signed_in.get(url + "/builds/web").status_code == 404
            first, = view["build_history"]
            assert not first["downloadable"] and first["revision"] == 1
            failed = url + "/attempts/" + first["attempt_id"]
            report = signed_in.get(failed + "/report").json()
            assert not report["passed"] and "TS2322" in report["checks"][-1]["detail"]
    assert view["status"] == "completed", view["verification"]
    previous, current = view["build_history"]
    assert previous == first and current["downloadable"] and current["revision"] == 2
    assert current["attempt_id"] != first["attempt_id"]
    assert signed_in.get(url + "/builds/web", params={"attempt_id": first["attempt_id"]}).status_code == 404
    assert signed_in.get(failed + "/report").json() == report
    original = signed_in.get(failed + "/source").content
    assert hashlib.sha256(original).hexdigest() == report["source_sha256"] == first["source_sha256"]
    with ZipFile(BytesIO(original)) as archive:
        assert archive.read("catalog.ts") == BROKEN.encode()
        assert archive.read("tests/catalog.test.ts") == SOURCE["tests/catalog.test.ts"].encode()
    package = signed_in.get(url + "/builds/web").content
    assert package == signed_in.get(url + "/source").content
    passed = signed_in.get(url + "/report").json()
    assert passed["passed"] and passed["source_sha256"] == hashlib.sha256(package).hexdigest()
    assert passed["manifest"]["runtime"] == "node_server"
    assert current["source_sha256"] == passed["source_sha256"]
    restored = url + "/attempts/" + current["attempt_id"]
    assert signed_in.get(restored + "/report").json() == passed
    assert signed_in.get(restored + "/source").content == package
    assert signed_in.get(url + "/builds/web", params={"attempt_id": current["attempt_id"]}).content == package
    checks = {item["name"]: item for item in passed["checks"]}
    assert checks["Regression protection"]["status"] == "passed"
    assert checks["Node tests"]["counts"]["passed"] == 2
    assert checks["API health"]["observed_http"] == 200 and checks["Chromium interaction"]["browser_version"]
    with ZipFile(BytesIO(package)) as archive:
        assert archive.read("catalog.ts") == SOURCE["catalog.ts"].encode()
        assert archive.read("tests/catalog.test.ts") == SOURCE["tests/catalog.test.ts"].encode()
        assert {"package.json", "package-lock.json", "tsconfig.json"} <= set(archive.namelist())
    assert report["source_sha256"] != passed["source_sha256"]
    folder = os.getenv("MEDHA_FACTORY_DEMO_OUT")
    if folder and DOCKER_REQUIRED:
        output = Path(folder) / "travel-node"
        output.mkdir(parents=True, exist_ok=True)
        (output / "source.zip").write_bytes(package)
        (output / "failed-source.zip").write_bytes(original)
        (output / "evidence.json").write_text(json.dumps({
            "version": 1, "inference": "recorded fixtures", "execution": "Docker",
            "failed_build": report, "repaired_build": passed,
        }, indent=2), encoding="utf-8")
