from __future__ import annotations

import re
import unicodedata
from collections import Counter

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.models import Document, DocumentChunk, Memory
from app.services.ai import embed_texts


def split_into_chunks(text: str, size: int = 1200, overlap: int = 160) -> list[str]:
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + size, len(cleaned))
        if end < len(cleaned):
            boundary = cleaned.rfind("\n", start + size // 2, end)
            if boundary > start:
                end = boundary
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _terms(value: str) -> Counter[str]:
    # Unicode-aware lexical matching: Indic vowel signs belong to their word.
    # Keep internal code/science punctuation but strip sentence delimiters.
    words = Counter()
    token: list[str] = []

    def finish() -> None:
        word = "".join(token).strip("_.-")
        if len(word) >= 2:
            words[word] += 1
        token.clear()

    for character in unicodedata.normalize("NFKC", value).casefold():
        if unicodedata.category(character)[0] in "LN" or character in "_+#.-":
            token.append(character)
        elif unicodedata.category(character)[0] == "M" and token:
            token.append(character)
        else:
            finish()
    finish()
    return words


def _lexical_score(query: Counter[str], content: str) -> float:
    words = _terms(content)
    if not query or not words:
        return 0.0
    common = set(query) & set(words)
    return sum(min(query[word], words[word]) for word in common) / max(1, sum(query.values()))


async def index_document(db: Session, document: Document, pages: list[str] | None = None) -> int:
    if pages is None:
        indexed = [(None, piece) for piece in split_into_chunks(document.extracted_text)]
    else:
        # Never cross a PDF page boundary; blank pages still count toward numbering.
        indexed = [(page, chunk) for page, text in enumerate(pages, 1) for chunk in split_into_chunks(text)]
    pieces = [piece for _, piece in indexed]
    # Bound embedding work for very large code dumps; lexical retrieval still covers every stored chunk.
    vectors = await embed_texts(pieces[:200]) if pieces else []
    chunks = []
    for index, (page_number, piece) in enumerate(indexed):
        vector = vectors[index] if index < len(vectors) else None
        chunks.append(DocumentChunk(
            document_id=document.id,
            user_id=document.user_id,
            project_id=document.project_id,
            chunk_index=index,
            page_number=page_number,
            content=piece,
            embedding=vector,
        ))
    db.add_all(chunks)
    db.commit()
    return len(chunks)


async def retrieve_context(db: Session, user_id: str, project_id: str | None, query: str, limit: int = 5) -> list[dict[str, str]]:
    if not project_id:
        return []
    statement = select(DocumentChunk).where(DocumentChunk.user_id == user_id)
    statement = statement.where(DocumentChunk.project_id == project_id)
    chunks = list(db.scalars(statement.options(selectinload(DocumentChunk.document))).all())
    if not chunks:
        return []

    query_vectors = await embed_texts([query]) if query else []
    query_vector = query_vectors[0] if query_vectors else None
    if query_vector and db.get_bind().dialect.name == "postgresql":
        vector_query = (
            select(DocumentChunk)
            .where(DocumentChunk.user_id == user_id, DocumentChunk.embedding.is_not(None))
            .order_by(DocumentChunk.embedding.cosine_distance(query_vector))
            .limit(limit)
            .options(selectinload(DocumentChunk.document))
        )
        vector_query = vector_query.where(DocumentChunk.project_id == project_id)
        ranked = list(db.scalars(vector_query).all())
        if ranked:
            chunks = ranked
        else:
            query_terms = _terms(query)
            chunks.sort(key=lambda item: _lexical_score(query_terms, item.content), reverse=True)
    else:
        query_terms = _terms(query)
        chunks.sort(key=lambda item: _lexical_score(query_terms, item.content), reverse=True)

    return [
        {"title": item.document.filename + (f" · page {item.page_number}" if item.page_number else ""), "url": f"document://{item.document_id}#chunk-{item.chunk_index + 1}", "snippet": item.content}
        for item in chunks[:limit]
    ]


def retrieve_memories(db: Session, user_id: str, project_id: str | None, query: str, limit: int = 4) -> list[Memory]:
    statement = select(Memory).where(Memory.user_id == user_id)
    if project_id:
        statement = statement.where((Memory.project_id == project_id) | (Memory.project_id.is_(None)))
    memories = list(db.scalars(statement).all())
    query_terms = _terms(query)
    memories.sort(key=lambda item: _lexical_score(query_terms, f"{item.label} {item.content}"), reverse=True)
    return memories[:limit]


_EVIDENCE_STOP = frozenset("the for and was were from this that with what when where which does how can did".split())


def evidence_payload(item: DocumentChunk) -> dict:
    return {
        "document_id": item.document_id, "filename": item.document.filename,
        "page": item.page_number, "chunk": item.chunk_index + 1, "passage": item.content,
    }


def find_evidence(
    db: Session, user_id: str, project_id: str, query: str, limit: int = 6,
    *, document_id: str | None = None,
) -> list[dict]:
    """Return only matching stored excerpts; do not generate answers or call a provider."""
    terms = _terms(query)
    for stop in _EVIDENCE_STOP:
        terms.pop(stop, None)
    if not terms:
        return []
    statement = (
        select(DocumentChunk)
        .where(DocumentChunk.user_id == user_id, DocumentChunk.project_id == project_id)
        .options(selectinload(DocumentChunk.document))
        .order_by(DocumentChunk.document_id, DocumentChunk.chunk_index)
        .limit(5001)
    )
    if document_id is not None:
        statement = statement.where(DocumentChunk.document_id == document_id)
    chunks = list(db.scalars(statement))
    if len(chunks) > 5000:
        raise ValueError("The project exceeds the current evidence search limit.")
    ranked = [(_lexical_score(terms, item.content), item) for item in chunks]
    ranked.sort(key=lambda row: row[0], reverse=True)
    return [
        evidence_payload(item) for score, item in ranked[:limit] if score > 0
    ]
