import pytest
from fastapi.testclient import TestClient

from app.db import SessionLocal
from app.models import Document, DocumentChunk, Project, User

from . import signup_details
from tests.test_evidence import sample_pdf


def test_saved_search_deduplication_and_access(signed_in: TestClient) -> None:
    c = signed_in
    project = c.post("/api/projects", json={"name": "Saved terms"}).json()["id"]
    path = f"/api/projects/{project}/research/searches"
    row = c.post(path, json={"query": "  battery interfaces  "}).json()
    assert row["query"] == "battery interfaces"
    assert c.post(path, json={"query": "battery interfaces"}).json()["id"] == row["id"]
    assert c.get(path).json() == [row]
    with TestClient(c.app) as other:
        assert other.post("/api/auth/register", json=signup_details("other-search@example.org", "test-password-123")).status_code == 201
        assert other.get(path).status_code == 404
        assert other.post(path, json={"query": "battery interfaces"}).status_code == 404
        assert other.delete(f"{path}/{row['id']}").status_code == 404
    assert c.delete(f"{path}/{row['id']}").status_code == 204
    assert c.get(path).json() == []


def test_comparison_links_stored_passage_and_preserves_missing_evidence(signed_in: TestClient) -> None:
    c = signed_in

    def project(name: str) -> str:
        return c.post("/api/projects", json={"name": name}).json()["id"]

    def upload(pid: str, filename: str, data: bytes, content_type: str) -> str:
        result = c.post(f"/api/projects/{pid}/documents", files={"file": (filename, data, content_type)})
        assert result.status_code == 201
        return result.json()["id"]

    pid = project("Lab notes")
    a = upload(pid, "lab.pdf", sample_pdf(), "application/pdf")
    b = upload(pid, "other.txt", b"The temperature was 23 degrees. No conductivity value.", "text/plain")
    outside = upload(project("Outside"), "separate.txt", b"Impedance 13 ohms.", "text/plain")
    path = f"/api/projects/{pid}/research"
    body = {"query": "impedance", "document_ids": [b, a]}
    result = c.post(path + "/compare", json=body)
    assert result.status_code == 200
    data = result.json()["documents"]
    assert [row["document_id"] for row in data] == [b, a]
    assert data[0]["passages"] == []
    page = data[1]["passages"][0]
    assert page["page"] == 3 and page["passage"] == "The impedance was 47 ohms."
    citation = f"{path}/citations/{a}/{page['chunk']}"
    assert c.get(citation).json() == page
    assert c.get(f"{path}/citations/{outside}/1").status_code == 404
    assert c.post(path + "/compare", json={**body, "document_ids": [a, outside]}).status_code == 404
    assert c.post(path + "/compare", json={**body, "document_ids": [a, a]}).status_code == 422

    with TestClient(c.app) as other:
        assert other.post("/api/auth/register", json=signup_details("other-compare@example.org", "test-password-123")).status_code == 201
        assert other.get(citation).status_code == 404
        assert other.post(path + "/compare", json=body).status_code == 404


@pytest.fixture
def cited_document(signed_in: TestClient) -> tuple[str, str]:
    pid = signed_in.post("/api/projects", json={"name": "Passage scope"}).json()["id"]
    path = f"/api/projects/{pid}"
    upload = signed_in.post(path + "/documents", files={"file": ("private.txt", b"Private reading.", "text/plain")})
    assert upload.status_code == 201
    return path, upload.json()["id"]


@pytest.mark.parametrize("target", ["document", "chunk"])
@pytest.mark.parametrize("scope", ["owner", "project"])
def test_citation_requires_matching_scope(
    signed_in: TestClient, cited_document: tuple[str, str], target: str, scope: str,
) -> None:
    path, doc_id = cited_document
    # Independent foreign keys allow a chunk and its parent to disagree on just one field.
    with SessionLocal.begin() as db:
        doc = db.get(Document, doc_id)
        row = doc if target == "document" else doc.chunks[0]
        if scope == "owner":
            other = User(email="other-citation@example.org", password_hash="unused")
            db.add(other)
            db.flush()
            row.user_id = other.id
        else:
            outside = Project(user_id=doc.user_id, name="Outside")
            db.add(outside)
            db.flush()
            row.project_id = outside.id

    response = signed_in.get(f"{path}/research/citations/{doc_id}/1")
    assert response.status_code == 404
    assert response.json() == {"detail": "Passage not found."}
    if target == "document":
        for endpoint in ("/evidence", "/research/search", "/research/reports"):
            result = signed_in.post(path + endpoint, json={"query": "reading"})
            assert result.status_code == 409
            assert "Private reading" not in result.text


def test_citation_rejects_duplicate_positions(signed_in: TestClient, cited_document: tuple[str, str]) -> None:
    path, doc_id = cited_document
    with SessionLocal.begin() as db:
        doc = db.get(Document, doc_id)
        db.add(DocumentChunk(document_id=doc_id, user_id=doc.user_id, project_id=doc.project_id,
                             chunk_index=0, content="Different reading."))

    response = signed_in.get(f"{path}/research/citations/{doc_id}/1")
    assert response.status_code == 404
    assert response.json() == {"detail": "Passage not found."}


def test_citation_never_substitutes_a_passage(signed_in: TestClient, cited_document: tuple[str, str]) -> None:
    path, doc_id = cited_document
    citation = f"{path}/research/citations/{doc_id}"
    assert signed_in.get(citation + "/1").json()["passage"] == "Private reading."
    for number in (0, 2, 1_000_001):
        response = signed_in.get(f"{citation}/{number}")
        assert response.status_code == 404
        assert response.json() == {"detail": "Passage not found."}

    assert signed_in.delete(f"{path}/documents/{doc_id}").status_code == 204
    response = signed_in.get(citation + "/1")
    assert response.status_code == 404
    assert response.json() == {"detail": "Passage not found."}


def test_unicode_terms_retrieve_marathi_from_digital_text(signed_in: TestClient) -> None:
    pid = signed_in.post("/api/projects", json={"name": "मराठी प्रयोगशाळा"}).json()["id"]
    path = f"/api/projects/{pid}"
    passage = "प्रतिबाधा 47 ओहम आहे."
    upload = signed_in.post(path + "/documents", files={"file": ("marathi.txt", passage.encode(), "text/plain")})
    assert upload.status_code == 201
    assert signed_in.post(path + "/evidence", json={"query": "प्रतिबाधा"}).json()[0]["passage"] == passage
    assert signed_in.post(path + "/evidence", json={"query": "प्रकाशसंश्लेषण"}).json() == []
