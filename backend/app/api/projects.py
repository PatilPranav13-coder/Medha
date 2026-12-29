from __future__ import annotations

from datetime import timezone
from io import BytesIO
from pathlib import PurePosixPath
from typing import Annotated
from urllib.parse import quote, urlsplit

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import Response
from pydantic import BaseModel, Field, StringConstraints, field_validator
from starlette.concurrency import run_in_threadpool
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.api.dependencies import get_current_user
from app.db import get_db
from app.models import Document, DocumentChunk, Project, User, utc_now
from app.schemas import DocumentView, ProjectCreate, ProjectUpdate, ProjectView
from app.services.library_files import IMAGE_TYPES, WORD_TYPES, validate_image, word_text
from app.services.retrieval import EvidenceMismatch, find_evidence, index_document
from app.services.storage import delete_original, read_original, save_original

router = APIRouter(prefix="/api/projects", tags=["projects"])
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".py", ".js", ".ts", ".tsx", ".jsx", ".html", ".css", ".json", ".csv", *IMAGE_TYPES, *WORD_TYPES}


class EvidenceRequest(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=300)]


class EvidencePassage(BaseModel):
    document_id: str
    filename: str
    page: int | None
    chunk: int
    passage: str


class DocumentProvenance(BaseModel):
    source_url: str = Field(default="", max_length=2000)
    license_label: str = Field(default="", max_length=160)

    @field_validator("source_url")
    @classmethod
    def http_source(cls, value: str) -> str:
        value = value.strip()
        if not value:
            return value
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("Use an HTTP or HTTPS source URL without credentials.")
        if any(ord(char) < 32 for char in value):
            raise ValueError("Source URL contains an invalid control character.")
        return value


def document_view(document: Document, chunk_count: int = 0) -> DocumentView:
    created_at = document.created_at
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    return DocumentView(
        id=document.id, filename=document.filename, extension=document.extension,
        size_bytes=document.size_bytes, created_at=created_at, chunk_count=chunk_count,
        sha256=document.sha256, source_url=document.source_url, license_label=document.license_label,
        original_available=bool(document.storage_key), training_allowed=False,
    )


def get_owned_document(db: Session, project_id: str, document_id: str, user_id: str) -> Document:
    get_owned_project(db, project_id, user_id)
    document = db.scalar(select(Document).where(
        Document.id == document_id, Document.project_id == project_id, Document.user_id == user_id,
    ))
    if document is None:
        raise HTTPException(404, "File not found.")
    return document


def original_bytes(document: Document) -> bytes:
    if not document.storage_key:
        raise HTTPException(404, "Original unavailable for this older upload. Re-upload it to preserve the original.")
    try:
        return read_original(document.storage_key, document.sha256)
    except FileNotFoundError as exc:
        raise HTTPException(404, "The original file is unavailable. Restore it from backup or re-upload it.") from exc
    except (ValueError, OSError) as exc:
        raise HTTPException(409, "The original failed its integrity check. Restore a verified copy before opening it.") from exc


def _extract_pdf(content: bytes) -> list[str]:
    from pypdf import PdfReader

    pdf = PdfReader(BytesIO(content))
    if len(pdf.pages) > 150:
        raise HTTPException(413, "The current PDF limit is 150 pages.")
    pages = []
    total = 0
    for page in pdf.pages:
        text = page.extract_text() or ""
        total += len(text)
        if total > 1_000_000:
            raise HTTPException(413, "The extracted text exceeds the current PDF limit.")
        pages.append(text)
    return pages


def get_owned_project(db: Session, project_id: str, user_id: str) -> Project:
    project = db.scalar(select(Project).where(Project.id == project_id, Project.user_id == user_id))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found.")
    return project


@router.get("", response_model=list[ProjectView])
def list_projects(db: Session = Depends(get_db), user: User = Depends(get_current_user)) -> list[Project]:
    return list(db.scalars(select(Project).where(Project.user_id == user.id).order_by(Project.updated_at.desc())).all())


@router.post("", response_model=ProjectView, status_code=status.HTTP_201_CREATED)
def create_project(body: ProjectCreate, db: Session = Depends(get_db), user: User = Depends(get_current_user)) -> Project:
    project = Project(user_id=user.id, **body.model_dump())
    db.add(project)
    db.commit()
    db.refresh(project)
    return project


@router.patch("/{project_id}", response_model=ProjectView)
def update_project(project_id: str, body: ProjectUpdate, db: Session = Depends(get_db), user: User = Depends(get_current_user)) -> Project:
    project = get_owned_project(db, project_id, user.id)
    for key, value in body.model_dump(exclude_unset=True).items():
        if value is None:
            raise HTTPException(status_code=422, detail=f"Project field '{key}' cannot be null.")
        setattr(project, key, value)
    db.commit()
    db.refresh(project)
    return project


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_project(project_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)) -> None:
    project = get_owned_project(db, project_id, user.id)
    keys = [doc.storage_key for doc in db.scalars(select(Document).where(
        Document.project_id == project_id, Document.user_id == user.id,
    ))]
    db.delete(project)
    db.commit()
    for key in keys:
        delete_original(key)


@router.get("/{project_id}/documents", response_model=list[DocumentView])
def list_documents(project_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)) -> list[DocumentView]:
    get_owned_project(db, project_id, user.id)
    documents = db.scalars(
        select(Document).where(Document.project_id == project_id, Document.user_id == user.id).options(selectinload(Document.chunks)).order_by(Document.created_at.desc())
    ).all()
    return [document_view(item, len(item.chunks)) for item in documents]


@router.post("/{project_id}/documents", response_model=DocumentView, status_code=status.HTTP_201_CREATED)
async def upload_document(
    project_id: str,
    file: UploadFile = File(...),
    source_url: str = Form(default="", max_length=2000),
    license_label: str = Form(default="", max_length=160),
    use_semantic: bool = Form(default=False),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> DocumentView:
    project = get_owned_project(db, project_id, user.id)
    try:
        provenance = DocumentProvenance(source_url=source_url, license_label=license_label)
    except ValueError as exc:
        raise HTTPException(422, "Use a valid HTTP(S) source URL and a licence label of at most 160 characters.") from exc
    filename = PurePosixPath((file.filename or "upload").replace("\\", "/")).name
    extension = PurePosixPath(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Choose a supported image, Word document, PDF, text, code or CSV file.")
    from app.core.config import settings

    content = await file.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        limit_mb = max(1, settings.max_upload_bytes // (1024 * 1024))
        raise HTTPException(status_code=413, detail=f"Files are limited to {limit_mb} MB.")
    pages = None
    try:
        if extension in IMAGE_TYPES:
            validate_image(extension, content)
            text = ""
        elif extension in WORD_TYPES:
            text = await run_in_threadpool(word_text, extension, content)
        elif extension == ".pdf":
            pages = await run_in_threadpool(_extract_pdf, content)
            text = "\n\n".join(pages)
        else:
            text = content.decode("utf-8-sig")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail="Nivaru could not read this file in the selected format.") from exc
    text = text.strip()
    if not text and extension not in {*IMAGE_TYPES, *WORD_TYPES, ".pdf"}:
        raise HTTPException(status_code=422, detail="No readable text was found in this file.")
    if len(text) > 1_000_000:
        raise HTTPException(413, "The extracted text exceeds the current document limit.")
    document = Document(
        user_id=user.id, project_id=project.id, filename=filename[:255], extension=extension,
        size_bytes=len(content), extracted_text=text,
        source_url=provenance.source_url, license_label=provenance.license_label, retrieved_at=utc_now(),
    )
    return await persist_document(db, document, content, pages=pages, use_semantic=use_semantic)


async def persist_document(db: Session, document: Document, content: bytes, *,
                           pages: list[str] | None = None, use_semantic: bool = False) -> DocumentView:
    try:
        key, digest = await run_in_threadpool(save_original, content)
    except ValueError as exc:
        raise HTTPException(413, "This file exceeds the configured storage limit.") from exc
    document.storage_key, document.sha256 = key, digest
    try:
        db.add(document)
        db.flush()
        chunk_count = 0
        if document.extracted_text and not document.producer:
            chunk_count = await index_document(db, document, pages, use_semantic=use_semantic)
        db.commit()
    except BaseException:
        db.rollback()
        delete_original(key)
        raise
    return document_view(document, chunk_count)


@router.delete("/{project_id}/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(project_id: str, document_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)) -> None:
    document = get_owned_document(db, project_id, document_id, user.id)
    key = document.storage_key
    db.delete(document)
    db.commit()
    delete_original(key)


@router.get("/{project_id}/documents/{document_id}/original")
def download_original(
    project_id: str, document_id: str, download: bool = False,
    db: Session = Depends(get_db), user: User = Depends(get_current_user),
) -> Response:
    document = get_owned_document(db, project_id, document_id, user.id)
    content = original_bytes(document)
    disposition = "attachment" if download or document.extension in WORD_TYPES else "inline"
    media_types = {**IMAGE_TYPES, **WORD_TYPES, ".pdf": "application/pdf"}
    if document.producer == "chart":
        media_types[".svg"] = "image/svg+xml"
    media_type = media_types.get(document.extension, "text/plain; charset=utf-8")
    return Response(content, media_type=media_type, headers={
        "Content-Disposition": f"{disposition}; filename*=UTF-8''{quote(document.filename, safe='')}",
        "Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff",
        # Uploaded HTML/SVG must never execute with Nivaru's authenticated origin.
        "Content-Security-Policy": "sandbox; default-src 'none'",
        "X-Document-SHA256": document.sha256 or "",
    })


@router.get("/{project_id}/documents/{document_id}/preview")
async def preview_document(
    project_id: str, document_id: str, page: int = Query(default=1, ge=1, le=150),
    db: Session = Depends(get_db), user: User = Depends(get_current_user),
) -> dict:
    document = get_owned_document(db, project_id, document_id, user.id)
    page_count_exact = True
    preview_method = "original_page_text"
    if document.extension == ".pdf" and document.storage_key:
        content = await run_in_threadpool(original_bytes, document)
        pages = await run_in_threadpool(_extract_pdf, content)
    elif document.extension == ".pdf":
        # Earlier releases retained page-numbered excerpts but not original PDFs.
        # Keep their citations usable without presenting snippets as the full page.
        chunks = list(db.scalars(select(DocumentChunk).where(
            DocumentChunk.document_id == document.id, DocumentChunk.project_id == project_id,
            DocumentChunk.user_id == user.id, DocumentChunk.page_number.is_not(None),
        ).order_by(DocumentChunk.chunk_index)))
        page_count_exact = False
        if chunks:
            last_known_page = max(chunk.page_number for chunk in chunks)
            pages = ["\n\n".join(chunk.content for chunk in chunks if chunk.page_number == number)
                     for number in range(1, last_known_page + 1)]
            preview_method = "stored_page_passages"
        else:
            pages = [document.extracted_text]
            preview_method = "legacy_document_text"
    else:
        pages = [document.extracted_text]
        preview_method = "stored_document_text"
    if page > len(pages):
        raise HTTPException(404, "Page not found.")
    text = pages[page - 1]
    retrieved_at = document.retrieved_at
    if retrieved_at is not None and retrieved_at.tzinfo is None:
        retrieved_at = retrieved_at.replace(tzinfo=timezone.utc)
    return {
        "document": document_view(document).model_dump(), "page": page, "total_pages": len(pages),
        "text": text[:40_000], "truncated": len(text) > 40_000,
        "retrieved_at": retrieved_at, "evidence_level": "uploaded_source",
        "page_count_exact": page_count_exact, "preview_method": preview_method,
    }


@router.patch("/{project_id}/documents/{document_id}/provenance", response_model=DocumentView)
def update_provenance(
    project_id: str, document_id: str, body: DocumentProvenance,
    db: Session = Depends(get_db), user: User = Depends(get_current_user),
) -> DocumentView:
    document = get_owned_document(db, project_id, document_id, user.id)
    document.source_url = body.source_url
    document.license_label = body.license_label
    db.commit()
    return document_view(document)


@router.post("/{project_id}/evidence", response_model=list[EvidencePassage])
def project_evidence(
    project_id: str, body: EvidenceRequest,
    db: Session = Depends(get_db), user: User = Depends(get_current_user),
) -> list[dict]:
    get_owned_project(db, project_id, user.id)
    try:
        return find_evidence(db, user.id, project_id, body.query)
    except EvidenceMismatch as exc:
        raise HTTPException(409, "The project evidence changed. Reload the project and retry.") from exc
