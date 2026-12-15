from dataclasses import replace
from io import BytesIO
from zipfile import ZipFile

from docx import Document
from pptx import Presentation
from pypdf import PdfReader
import pytest

from app.api import creative

BASE = "/api/creative"
DRAFT = {"title": "Lake & sky", "text": "## Phase one\nRead <x> & y.\n## Phase two\nThe last point."}
RGB = bytes([45, 174, 6]) * 224**2
BINARY = {"Content-Type": "application/octet-stream"}


def test_login_and_no_user_selected_urls(client, signed_in):
    # Use a separate cookie jar. Never read an arbitrary project, URL or message ID.
    from fastapi.testclient import TestClient
    anon = TestClient(client.app)
    assert anon.post(BASE+"/vision", content=RGB, headers=BINARY).status_code == 401
    assert anon.post(BASE+"/export/docx", json=DRAFT).status_code == 401
    for field in ("url", "message_id", "project_id"):
        assert signed_in.post(BASE+"/export/pdf", json={**DRAFT, field: "test"}).status_code == 422


@pytest.mark.parametrize("kind", ["pdf", "docx", "pptx"])
def test_office_roundtrip(signed_in, kind):
    response = signed_in.post(BASE+"/export/"+kind, json=DRAFT)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["content-disposition"] == f'attachment; filename="medha.{kind}"'
    assert response.headers["x-content-type-options"] == "nosniff"
    buf = BytesIO(response.content)
    if kind == "pdf":
        data = "".join(p.extract_text() for p in PdfReader(buf).pages)
    elif kind == "docx":
        data = " ".join(p.text for p in Document(buf).paragraphs)
    else:
        slides = Presentation(buf).slides
        assert len(slides) == 3
        data = " ".join(shape.text for page in slides for shape in page.shapes)
    if kind != "pdf":
        with ZipFile(buf) as z:
            assert z.testzip() is None
            assert all(b'TargetMode="External"' not in z.read(name) for name in z.namelist() if name.endswith(".rels"))
    for marker in ("Lake & sky", "Phase one", "Read <x> & y.", "Phase two", "The last point."):
        assert marker in data


def test_bounds_and_pagination(signed_in):
    for text in (" \n", "bad\x00", "x"*20001, "a\n"*605, "# Part\n"*65, "```"):
        assert signed_in.post(BASE+"/export/pdf", json={"title":"x", "text":text}).status_code == 422
    assert signed_in.post(BASE+"/export/exe", json=DRAFT).status_code == 422
    doc = {"title":"notes", "text":"An example line.\n"*80 + "END"}
    pdf = PdfReader(BytesIO(signed_in.post(BASE+"/export/pdf", json=doc).content))
    assert len(pdf.pages) > 1 and "END" in pdf.pages[-1].extract_text()
    deck = Presentation(BytesIO(signed_in.post(BASE+"/export/pptx", json=doc).content))
    assert "END" in deck.slides[-1].shapes[-1].text


def test_frame_is_fixed_size_and_never_fetched(signed_in, monkeypatch):
    monkeypatch.setattr(creative, "settings", replace(creative.settings, vision_dir=""))
    assert signed_in.post(BASE+"/vision", content=RGB, headers=BINARY).status_code == 503
    monkeypatch.setattr(creative, "settings", replace(creative.settings, vision_dir="/private/model"))
    seen = []

    class Observer:
        def classify(self, raw):
            seen.append(raw)
            return [{"label":"demo", "score":.5}]

    monkeypatch.setattr(creative, "classifier", lambda _: Observer())
    for content in (b"short", RGB+b"x", b"https://example.org"):
        assert signed_in.post(BASE+"/vision", content=content, headers=BINARY).status_code == 422
    response = signed_in.post(BASE+"/vision", content=RGB, headers=BINARY)
    assert response.json()["predictions"][0]["label"] == "demo"
    assert seen == [RGB]

    def fail(_):
        raise ValueError("private details")

    monkeypatch.setattr(creative, "classifier", fail)
    response = signed_in.post(BASE+"/vision", content=RGB, headers=BINARY)
    assert response.status_code == 503 and "private" not in response.text


def test_creative_tools_apply_request_budgets(signed_in):
    for _ in range(10):
        signed_in.post(BASE+"/vision", headers=BINARY, content=b"small")
    result = signed_in.post(BASE+"/vision", content=RGB, headers=BINARY)
    assert result.status_code == 429


def test_invalid_media_and_serialization_are_bounded(signed_in, monkeypatch):
    response = signed_in.post(BASE+"/vision", content=b"\xff"*150528, headers={"Content-Type": "application/json"})
    assert response.status_code == 415
    monkeypatch.setattr(creative, "settings", replace(creative.settings, vision_dir="/test"))
    with creative._vision:
        assert signed_in.post(BASE+"/vision", content=RGB, headers=BINARY).status_code == 429
    with creative._capacity, creative._capacity:
        assert signed_in.post(BASE+"/export/docx", json=DRAFT).status_code == 429
    body = {"title": "Café", "text": "こんにちは"}
    assert signed_in.post(BASE+"/export/pdf", json=body).status_code == 422
    word = signed_in.post(BASE+"/export/docx", json=body)
    assert Document(BytesIO(word.content)).paragraphs[-1].text == body["text"]
    long_text = {"title": "Example", "text": "W"*2400}
    pdf = PdfReader(BytesIO(signed_in.post(BASE+"/export/pdf", json=long_text).content))
    assert sum(page.extract_text().count("W") for page in pdf.pages) == 2400


def test_chat_uses_the_tutor_without_overriding_code_or_research(signed_in, monkeypatch):
    from app.api import conversations
    from app.intelligence.planning import chat_mode
    from .test_chat_safety import completed

    for mode in ("chat", "research", "code"):
        assert chat_mode(mode) == mode
    with pytest.raises(ValueError):
        chat_mode("factory")

    seen = []

    async def reply(messages, *args, **kwargs):
        seen.append(messages)
        yield "Begin with a diagram."

    monkeypatch.setattr(conversations, "stream_chat", reply)
    route = "/api/conversations"
    record = signed_in.post(route, json={"mode": "chat"}).raise_for_status().json()
    conversation = route + "/" + record["id"]
    for question in ("Teach me about lunar phases.", "How do I check my answer?"):
        text, event = completed(signed_in.post(conversation + "/messages", json={
            "content": question, "search_mode": "off", "contribute_to_pool": False,
        }))
        assert text == "Begin with a diagram."
    assert conversations.MODE_INSTRUCTIONS["chat"] in seen[-1][0]["content"]
    assert conversations.MODE_INSTRUCTIONS["code"] not in seen[-1][0]["content"]
    assert [m["content"] for m in seen[-1][-3:]] == [
        "Teach me about lunar phases.", "Begin with a diagram.", "How do I check my answer?"
    ]
    assert signed_in.get(conversation).json()["mode"] == "chat"
