from __future__ import annotations

from io import BytesIO

from fastapi.testclient import TestClient
from . import signup_details
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject


def sample_pdf() -> bytes:
    writer = PdfWriter()
    for value in ("Overview of laboratory equipment", "", "The impedance was 47 ohms."):
        page = writer.add_blank_page(300, 300)
        if not value:
            continue
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)}),
        })
        text = DecodedStreamObject()
        text.set_data(f"BT /F1 12 Tf 20 250 Td ({value}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(text)
    result = BytesIO()
    writer.write(result)
    return result.getvalue()


def test_pdf_evidence_keeps_original_page_number_and_never_crosses_users(signed_in: TestClient):
    client = signed_in
    project = client.post("/api/projects", json={"name": "Engineering notes"}).json()
    prefix = f"/api/projects/{project['id']}"
    result = client.post(prefix + "/documents", files={"file": ("lab.pdf", sample_pdf(), "application/pdf")})
    assert result.status_code == 201
    assert result.json()["chunk_count"] == 2

    hit = client.post(prefix + "/evidence", json={"query": "impedance"}).json()
    assert len(hit) == 1
    assert hit[0]["page"] == 3
    assert hit[0]["filename"] == "lab.pdf"
    assert hit[0]["passage"] == "The impedance was 47 ohms."
    assert client.post(prefix + "/evidence", json={"query": "What was the yield strength?"}).json() == []

    with TestClient(client.app) as other:
        assert other.post("/api/auth/register", json=signup_details("different@example.org", "other-local-password")).status_code == 201
        assert other.post(prefix + "/evidence", json={"query": "impedance"}).status_code == 404
