from __future__ import annotations

import base64
import json
import struct
import uuid
import zlib
from dataclasses import replace
from io import BytesIO
from xml.etree import ElementTree
from zipfile import ZIP_DEFLATED, ZipFile

import httpx
from sqlalchemy import select

from . import signup_details

from app.db import SessionLocal
from app.models import Conversation, Document, Message
from app.services import library_plugins
from tests.test_workflows import approved_run, create as create_run


def png(width=2, height=2):
    def chunk(kind, content):
        return struct.pack(">I", len(content)) + kind + content + struct.pack(">I", zlib.crc32(kind + content))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
            chunk(b"IDAT", zlib.compress(b"\0\x12\x34\x56\x78\x90\xab" * 2)) + chunk(b"IEND", b""))


def word(xml=None):
    types = '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>'
    relations = '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="r1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>'
    xml = xml or '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Beam measurement</w:t></w:r></w:p></w:body></w:document>'
    output = BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", types)
        archive.writestr("_rels/.rels", relations)
        archive.writestr("word/document.xml", xml)
    return output.getvalue()


def project_path(client, name="Measurements"):
    response = client.post("/api/projects", json={"name": name})
    assert response.status_code == 201
    return "/api/projects/" + response.json()["id"]


def upload(client, path, filename, content):
    return client.post(path + "/documents", files={"file": (filename, content)})


def chart_request():
    return {"plugin": "chart", "title": "A & B <plot>", "points": [[1, 7], [2, 7]], "request_id": str(uuid.uuid4())}


def test_uploads_and_existing_reports_share_project_library(signed_in):
    client = signed_in
    project = project_path(client)
    library = project + "/library"
    image = upload(client, project, "sample.png", png())
    assert image.status_code == 201 and image.json()["chunk_count"] == 0
    original = client.get(project + "/documents/" + image.json()["id"] + "/original")
    assert original.content == png() and original.headers["content-type"] == "image/png"
    assert original.headers["x-content-type-options"] == "nosniff"
    doc = upload(client, project, "results.docx", word())
    assert doc.status_code == 201 and doc.json()["chunk_count"] > 0
    doc_path = project + "/documents/" + doc.json()["id"]
    assert "Beam measurement" in client.get(doc_path + "/preview").json()["text"]
    assert client.get(doc_path + "/original").headers["content-disposition"].startswith("attachment")
    report = client.post(project + "/research/reports", json={"query": "beam measurement"}).json()
    run = create_run(client, project.split("/")[-1], "csv_summary", {"column": "v", "csv_text": "v\n4\n6\n8\n"})
    assert {row["record_type"] for row in client.get(library).json()["items"]} == {"file", "report"}
    approved_run(client, project.split("/")[-1], run)
    generated = client.get(library, params={"origin": "generated", "kind": "document"}).json()["items"]
    assert {row["id"] for row in generated} == {report["id"], run["id"]}
    assert client.get(project + "/research/reports/" + report["id"] + "/export").status_code == 200
    assert client.get(project + "/runs/" + run["id"] + "/report").status_code == 200
    assert [row["id"] for row in client.get(library, params={"q": "SAMPLE", "kind": "image"}).json()["items"]] == [image.json()["id"]]
    first = client.get(library, params={"limit": 2}).json()
    second = client.get(library, params={"limit": 2, "offset": 2}).json()
    assert first["has_more"] and not second["has_more"]
    assert len({row["id"] for row in first["items"] + second["items"]}) == 4


def test_images_and_word_enforce_format_and_bounds(signed_in):
    path = project_path(signed_in)
    cases = [
        ("fake.png", b"<html><h1>disguised</h1></html>", 422),
        ("corrupt.png", png()[:-14] + b"xx" + png()[-12:], 422),
        ("too-large.png", png(100_000, 100_000), 413),
        ("inline.svg", b"<svg/>", 415),
        ("fake.doc", b"ordinary text", 422),
        ("corrupt.docx", b"not a zip", 422),
        ("declaration.docx", word('<!DOCTYPE doc [<!ENTITY sample "example">]><doc>&sample;</doc>'), 422),
        ("oversize.docx", word("x" * 4_000_001), 413),
    ]
    for name, content, status in cases:
        assert upload(signed_in, path, name, content).status_code == status
    assert not signed_in.get(path + "/library").json()["items"]


def test_plugin_scope_retry_chart_and_private_access(signed_in):
    client = signed_in
    project, other = project_path(client), project_path(client, "Different")
    library = project + "/library"
    endpoint = library + "/plugins/chart"
    chart = chart_request()
    assert all(not p["enabled"] for p in client.get(library + "/plugins").json())
    assert client.post(library + "/generate", json=chart).status_code == 409
    assert client.post(library + "/plugins/unknown").status_code == 404
    for _ in range(2):
        assert client.post(endpoint).status_code == 204
    assert client.post(other + "/library/generate", json=chart).status_code == 409
    made = client.post(library + "/generate", json=chart)
    assert made.status_code == 201, made.text
    assert client.post(library + "/generate", json=chart).json()["id"] == made.json()["id"]
    path = project + "/documents/" + made.json()["id"]
    svg = client.get(path + "/original")
    assert svg.headers["content-type"] == "image/svg+xml" and "sandbox" in svg.headers["content-security-policy"]
    assert ElementTree.fromstring(svg.content).find("{*}title").text == chart["title"]
    assert len(client.get(library).json()["items"]) == 1
    assert client.delete(endpoint).status_code == 204
    assert client.post(library + "/generate", json=chart_request()).status_code == 409
    assert client.get(path + "/original?download=true").content == svg.content

    client.post("/api/auth/logout")
    assert client.get(library).status_code == 401
    assert client.post("/api/auth/register", json=signup_details("second@example.com", "second-test-password")).status_code == 201
    for method, endpoint, kwargs in [
        ("GET", library, {}), ("GET", library + "/plugins", {}), ("POST", library + "/plugins/chart", {}),
        ("DELETE", library + "/plugins/chart", {}), ("POST", library + "/generate", {"json": chart}),
        ("GET", path + "/original", {}), ("GET", path + "/preview", {}), ("DELETE", path, {}),
    ]:
        assert client.request(method, endpoint, **kwargs).status_code == 404


def test_provider_results_are_bounded_and_project_scoped(signed_in, monkeypatch):
    client = signed_in
    project = project_path(client)
    library = project + "/library"
    for plugin in ("document", "image"):
        assert client.post(library + "/plugins/" + plugin).status_code == 204
    draft = {"plugin": "document", "title": "Report", "prompt": "Draft a steel beam inspection record.",
             "request_id": str(uuid.uuid4())}
    observed = []

    async def stream(messages, model):
        observed.append(messages)
        yield "# Inspection\n"
        yield "Record."

    monkeypatch.setattr(library_plugins, "stream_chat", stream)
    result = client.post(library + "/generate", json=draft)
    assert result.status_code == 201, result.text
    assert result.json()["chunk_count"] == 0
    assert client.get(project + "/documents/" + result.json()["id"] + "/original").text == "# Inspection\nRecord."
    assert client.post(library + "/generate", json=draft).json()["id"] == result.json()["id"]
    assert len(observed) == 1
    image = {**draft, "plugin": "image", "title": "Plate", "request_id": str(uuid.uuid4())}
    assert client.post(library + "/generate", json=image).status_code == 503
    assert client.post(library + "/generate", json={**image, "url": "https://unconfigured.invalid"}).status_code == 422

    monkeypatch.setattr(library_plugins, "settings", replace(library_plugins.settings, image_generation_url="http://image.invalid"))
    real_client = httpx.AsyncClient
    response = {"images": [base64.b64encode(png()).decode()]}

    def provider(request):
        assert str(request.url) == "http://image.invalid/sdapi/v1/txt2img"
        assert json.loads(request.content) == {"prompt": draft["prompt"], "width": 512, "height": 512,
                                               "steps": 20, "batch_size": 1, "n_iter": 1}
        return httpx.Response(200, json=response)

    monkeypatch.setattr(library_plugins.httpx, "AsyncClient",
                        lambda **kwargs: real_client(transport=httpx.MockTransport(provider), **kwargs))
    generated = client.post(library + "/generate", json=image)
    assert generated.status_code == 201, generated.text
    assert client.get(project + "/documents/" + generated.json()["id"] + "/original").content == png()
    response["images"] = ["invalid image"]
    assert client.post(library + "/generate", json={**image, "request_id": str(uuid.uuid4())}).status_code == 502
    assert len(client.get(library).json()["items"]) == 2


def test_only_owned_replies_can_be_saved_and_survive_chat_deletion(signed_in):
    client = signed_in
    project = project_path(client)
    other = project_path(client, "Other")
    chat_id = client.post("/api/conversations", json={"project_id": project.split("/")[-1]}).json()["id"]
    with SessionLocal() as db:
        question = Message(conversation_id=chat_id, role="user", content="My private question")
        reply = Message(conversation_id=chat_id, role="assistant", content="A project-scoped answer.")
        db.add_all((question, reply))
        db.commit()
        question_id, reply_id = question.id, reply.id

    def save(where, msg):
        return client.post(where + "/library/replies/" + msg, json={"title": "Answer"})

    assert save(project, question_id).status_code == 404
    assert save(other, reply_id).status_code == 404
    result = save(project, reply_id)
    assert result.status_code == 201, result.text
    assert save(project, reply_id).json()["id"] == result.json()["id"]
    client.post("/api/auth/logout")
    assert client.post("/api/auth/register", json=signup_details("unauthorized@example.com", "second-test-password")).status_code == 201
    outsider = project_path(client, "Outsider project")
    assert save(outsider, reply_id).status_code == 404
    assert save(project, reply_id).status_code == 404
    with SessionLocal() as db:
        db.delete(db.get(Conversation, chat_id))
        db.commit()
        doc = db.scalar(select(Document).where(Document.id == result.json()["id"]))
        assert doc.extracted_text == "A project-scoped answer."


def test_generation_is_rate_limited(signed_in):
    project = project_path(signed_in)
    broken = chart_request()
    for _ in range(10):
        assert signed_in.post(project + "/library/generate", json=broken).status_code == 409
    assert signed_in.post(project + "/library/generate", json=broken).status_code == 429


def test_disabling_plugin_while_it_runs_prevents_late_file(signed_in, monkeypatch):
    from app.models import ProjectPlugin

    project = project_path(signed_in)
    library = project + "/library"
    assert signed_in.post(library + "/plugins/document").status_code == 204

    async def disabled_during_generation(body):
        with SessionLocal() as db:
            db.delete(db.get(ProjectPlugin, (project.split("/")[-1], "document")))
            db.commit()
        return library_plugins.GeneratedFile(".md", b"late", "late")

    monkeypatch.setattr(library_plugins, "draft_file", disabled_during_generation)
    result = signed_in.post(library + "/generate", json={
        "plugin": "document", "title": "Report", "request_id": str(uuid.uuid4()), "prompt": "Write report."
    })
    assert result.status_code == 409
    assert signed_in.get(library).json()["items"] == []


def test_symbol_plugin_is_owner_scoped_opt_in_and_bounded(signed_in, monkeypatch):
    client = signed_in
    project = project_path(client)
    library = project + "/library"
    other = project_path(client, "Other") + "/library"
    recognize = library + "/symbols/recognize"
    crop = {"pixels": [200] * 1024}
    body = {"plugin": "symbols", "shape": "data", "request_id": str(uuid.uuid4()), "title": "Source"}
    monkeypatch.setattr(library_plugins, "settings", replace(library_plugins.settings, symbol_checkpoint=""))
    assert client.post(recognize, json=crop).status_code == 409
    assert client.post(library + "/plugins/symbols").status_code == 204
    assert client.post(other + "/symbols/recognize", json=crop).status_code == 409
    assert client.post(recognize, json=crop).status_code == 503
    assert client.post(library + "/generate", json=body).status_code == 503
    for bad in [[0]*1023, [0]*1025, *([0]*1023+[v] for v in [256, -1, False, 1.2, "1"])]:
        assert client.post(recognize, json={"pixels": bad}).status_code == 422
    assert client.post(recognize, json={**crop, "path": "x"}).status_code == 422
    for invalid in [{"shape": "other"}, {"stroke": 1}, {"stroke": 7}, {"path": "x"}]:
        assert client.post(library + "/generate", json={**body, **invalid}).status_code == 422

    class Local:
        def recognize(self, pixels):
            assert pixels == bytes([200]*1024)
            return None

        def png(self, name, stroke):
            assert (name, stroke) == ("data", 4)
            return png()

    monkeypatch.setattr(library_plugins, "symbol_model", Local)
    assert client.post(recognize, json=crop).json() == {"symbol": None}
    made = client.post(library + "/generate", json=body)
    assert made.status_code == 201
    assert client.post(library + "/generate", json=body).json()["id"] == made.json()["id"]
    original = project + "/documents/" + made.json()["id"] + "/original"
    assert client.get(original).content == png()
    assert len(client.get(library).json()["items"]) == 1
    client.post("/api/auth/logout")
    assert client.post(recognize, json=crop).status_code == 401
    assert client.post("/api/auth/register", json=signup_details("another@example.com", "another-test-password")).status_code == 201
    assert client.post(recognize, json=crop).status_code == 404
    assert client.get(original).status_code == 404
