from __future__ import annotations

import re
import math
import unicodedata
from collections import Counter
from collections.abc import Sequence
from numbers import Real
from urllib.parse import urlencode

from sqlalchemy import Select, or_, select
from sqlalchemy.orm import Session, joinedload

from app.models import Document, DocumentChunk, Memory, Project, utc_now
from app.core.config import settings
from app.services.ai import embed_texts


def split_into_chunks(text: str, size: int = 1200, overlap: int = 160) -> list[str]:
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Invalid passage size or overlap.")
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


_SCIENTIFIC_DASHES = str.maketrans({"−": "-", "‐": "-", "‑": "-", "–": "-"})


def _terms(value: str) -> Counter[str]:
    # Unicode-aware lexical matching: Indic vowel signs belong to their word.
    # Keep internal code/science punctuation but strip sentence delimiters.
    words = Counter()
    token: list[str] = []

    def finish() -> None:
        # Sentence punctuation can be discarded, the sign of a temperature
        # or voltage cannot. Preserve fractional values and single digits.
        word = "".join(token).strip("_").rstrip(".-")
        if not re.match(r"^[+-]?(?:\d|\.\d)", word):
            word = word.lstrip(".-")
        elif word.startswith("+"):
            word = word[1:]
        if len(word) >= 2 or word.isdecimal():
            words[word] += 1
        token.clear()

    for character in unicodedata.normalize("NFKC", value).casefold().translate(_SCIENTIFIC_DASHES):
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


async def index_document(
    db: Session, document: Document, pages: list[str] | None = None, *, use_semantic: bool = False,
) -> int:
    if pages is None:
        indexed = [(None, piece) for piece in split_into_chunks(document.extracted_text)]
    else:
        # Never cross a PDF page boundary; blank pages still count toward numbering.
        indexed = [(page, chunk) for page, text in enumerate(pages, 1) for chunk in split_into_chunks(text)]
    pieces = [piece for _, piece in indexed]
    # Bound embedding work for very large code dumps; lexical retrieval still covers every stored chunk.
    # Uploads stay local unless the owner explicitly opts into this provider transfer.
    vectors = await embed_texts(pieces[:200]) if pieces and use_semantic else []
    # Dropping a bad vector must not shift all later embeddings onto the wrong passages.
    if len(vectors) != len(pieces[:200]):
        vectors = []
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
            embedding_model=settings.embedding_model if vector else None,
        ))
    db.add_all(chunks)
    db.flush()
    return len(chunks)


class EvidenceIntegrityError(ValueError):
    """A stored reference is ambiguous or disagrees with its parent document."""

    def __init__(self) -> None:
        super().__init__("evidence_integrity_error")


class EvidenceLimitError(ValueError):
    """An evidence request exceeds the bounded search size."""


def passage_query(user_id: str, project_id: str) -> Select[tuple[DocumentChunk]]:
    # The three owner fields are independent foreign keys. A legacy or
    # inconsistent chunk must never lend its scope to a different document.
    parent = DocumentChunk.document.and_(Document.user_id == user_id, Document.project_id == project_id)
    return (select(DocumentChunk)
            .join(Project, Project.id == DocumentChunk.project_id)
            .where(DocumentChunk.user_id == user_id, DocumentChunk.project_id == project_id,
                   Project.user_id == user_id)
            .options(joinedload(parent).load_only(Document.filename))
            .execution_options(populate_existing=True))


def _project_chunks(
    db: Session, user_id: str, project_id: str, document_id: str | None = None,
) -> list[DocumentChunk]:
    statement = (passage_query(user_id, project_id)
                 .order_by(DocumentChunk.document_id, DocumentChunk.chunk_index).limit(5001))
    if document_id is not None:
        statement = statement.where(DocumentChunk.document_id == document_id)
    chunks = list(db.scalars(statement))
    if len(chunks) > 5000:
        raise EvidenceLimitError("The project exceeds the current evidence search limit of 5,000 passages.")
    previous = None
    for item in chunks:
        key = (item.document_id, item.chunk_index)
        if item.document is None or key == previous or not 0 <= item.chunk_index < 1_000_000:
            raise EvidenceIntegrityError()
        previous = key
    return chunks


def _rank_lexical(chunks: list[DocumentChunk], query: str) -> list[tuple[float, DocumentChunk]]:
    terms = _terms(query)
    for stop in _EVIDENCE_STOP:
        terms.pop(stop, None)
    if not terms or not chunks:
        return []
    counters = [_terms(item.content) for item in chunks]
    lengths = [sum(counter.values()) for counter in counters]
    average = sum(lengths) / max(1, len(lengths)) or 1
    # Many technical queries contain thousands of terms. Visit only matches
    # in each short chunk, preserving query order for deterministic ties.
    order = {term: index for index, term in enumerate(terms)}
    matches = [sorted(order.keys() & counter.keys(), key=order.__getitem__) for counter in counters]
    frequencies = Counter(term for matched in matches for term in matched)
    idfs = {term: math.log(1 + (len(chunks) - count + 0.5) / (count + 0.5))
            for term, count in frequencies.items()}
    ranked = []
    # BM25 rewards distinctive terms and avoids favouring large repeated passages.
    for item, counter, length, matched in zip(chunks, counters, lengths, matches):
        score = 0.0
        for term in matched:
            count = counter[term]
            score += idfs[term] * count * 2.2 / (count + 1.2 * (0.25 + 0.75 * length / average))
        if score > 0:
            ranked.append((score, item))
    return sorted(ranked, key=lambda row: (-row[0], row[1].document_id, row[1].chunk_index))


def _cosine(left: Sequence[float], right: Sequence[float]) -> float | None:
    """Handle PostgreSQL float32 arrays and reject unusable vectors from older indexes."""
    try:
        if len(left) != len(right) or not len(left):
            return None
        if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v)
               for vector in (left, right) for v in vector):
            return None
        # Python floats avoid float32 multiplication overflow and underflow.
        a, b = math.hypot(*left), math.hypot(*right)
        if not a or not b or not math.isfinite(a) or not math.isfinite(b):
            return None
        return math.fsum((float(x) / a) * (float(y) / b) for x, y in zip(left, right))
    except (ValueError, TypeError, OverflowError):
        return None


def _eligible(chunks: list[DocumentChunk]) -> list[DocumentChunk]:
    return [item for item in chunks if settings.embedding_model and item.embedding is not None
            and item.embedding_model == settings.embedding_model]


async def search_evidence(
    db: Session, user_id: str, project_id: str, query: str, *, use_semantic: bool = False, limit: int = 8,
) -> dict:
    if type(use_semantic) is not bool or type(limit) is not int or not 1 <= limit <= 64:
        raise ValueError("Invalid evidence search options.")
    chunks = _project_chunks(db, user_id, project_id)
    semantic: list[tuple[float, DocumentChunk]] = []
    fallback = None
    eligible = _eligible(chunks)
    if use_semantic and eligible:
        # Release the connection during I/O. Rebuild both rankings from a fresh
        # snapshot even on provider failure. Sources may have changed or vanished.
        db.close()
        del chunks, eligible
        vectors = await embed_texts([query])
        chunks = _project_chunks(db, user_id, project_id)
        eligible = _eligible(chunks)
        if len(vectors) != 1:
            fallback = "The embedding provider is unavailable. Using local keyword search."
        elif eligible:
            comparable = False
            for item in eligible:
                similarity = _cosine(vectors[0], item.embedding)
                if similarity is not None:
                    comparable = True
                    if similarity >= 0.2:
                        semantic.append((similarity, item))
            if not comparable:
                fallback = "No compatible embedding vectors. Using local keyword search."
            semantic.sort(key=lambda row: (-row[0], row[1].document_id, row[1].chunk_index))
    if use_semantic and not eligible:
        fallback = "No passages have embeddings for the configured model. Using local keyword search."
    lexical = _rank_lexical(chunks, query)
    if use_semantic and eligible and fallback is None:
        scores: dict[str, float] = {}
        by_id: dict[str, DocumentChunk] = {}
        for ranking in (lexical, semantic):
            for rank, (_, item) in enumerate(ranking[:64], 1):
                scores[item.id] = scores.get(item.id, 0) + 1 / (60 + rank)
                by_id[item.id] = item
        ranked = sorted(scores, key=lambda item_id: (-scores[item_id], item_id))[:limit]
        passages = [dict(evidence_payload(by_id[item_id]), score=round(scores[item_id], 8)) for item_id in ranked]
        method = "hybrid_bm25_cosine_rrf"
    else:
        passages = [dict(evidence_payload(item), score=round(score, 8)) for score, item in lexical[:limit]]
        method = "local_bm25"
    return {"query": query, "method": method, "fallback_reason": fallback, "passages": passages,
            "indexed_passages": len(chunks), "semantic_passages": len(eligible),
            "embedding_model": settings.embedding_model if method.startswith("hybrid") else None}


async def retrieve_context(db: Session, user_id: str, project_id: str | None, query: str, limit: int = 5,
                           *, use_semantic: bool = False) -> list[dict[str, str]]:
    if not project_id:
        return []
    results = await search_evidence(db, user_id, project_id, query, use_semantic=use_semantic, limit=limit)
    return [
        {"title": item["filename"] + (f" · page {item['page']}" if item["page"] else ""),
         "url": f"/api/projects/{project_id}/research/citations/{item['document_id']}/{item['chunk']}",
         "reader_path": "/papers/reader?" + urlencode({"project": project_id, "document": item["document_id"],
                                                       "chunk": item["chunk"], "page": item["page"] or 1}),
         "snippet": item["passage"]}
        for item in results["passages"]
    ]


def retrieve_memories(db: Session, user_id: str, project_id: str | None, query: str, limit: int = 6, query_embedding: list[float] | None = None) -> list[Memory]:
    """Retrieve a bounded, relevant set without loading the user's entire memory store.

    Global memories are visible in project conversations. Project memories are
    visible only in that same project. Expired records are never injected.
    """
    limit = min(max(int(limit), 1), 12)
    now = utc_now()
    statement = select(Memory).where(
        Memory.user_id == user_id,
        or_(Memory.valid_until.is_(None), Memory.valid_until > now),
    )
    if project_id:
        statement = statement.where((Memory.project_id == project_id) | (Memory.project_id.is_(None)))
    else:
        # A general conversation must not inherit another project's research context.
        statement = statement.where(Memory.project_id.is_(None))

    # SQL-side ordering and a hard candidate cap bound DB transfer and Python ranking.
    candidates = list(db.scalars(
        statement.order_by(Memory.importance.desc(), Memory.created_at.desc()).limit(300)
    ).all())
    query_terms = _terms(query)
    if not query_terms:
        return candidates[:limit]

    normalized_query = unicodedata.normalize("NFKC", query).casefold().strip()
    ranked: list[tuple[float, Memory]] = []
    for item in candidates:
        searchable = f"{item.label} {item.content}"
        lexical = _lexical_score(query_terms, searchable)
        semantic = 0.0
        if (query_embedding is not None and item.embedding is not None
                and item.embedding_model == settings.embedding_model):
            semantic = max(0.0, _cosine(query_embedding, item.embedding) or 0.0)
        normalized_searchable = unicodedata.normalize("NFKC", searchable).casefold()
        phrase_bonus = 0.2 if normalized_query and normalized_query in normalized_searchable else 0.0
        # Semantic similarity supplements lexical relevance; it never bypasses
        # the already-applied owner, project and expiry filters.
        score = lexical + semantic * 0.75 + phrase_bonus + item.importance * 0.015 + item.confidence * 0.01
        if lexical > 0 or semantic > 0:
            ranked.append((score, item))
    ranked.sort(key=lambda row: (row[0], row[1].importance, row[1].created_at, row[1].id), reverse=True)
    # Keep high-priority global preferences/project facts available alongside
    # query matches. Lexical ranking determines the leading records; remaining
    # slots are filled from the already-authorized importance/recency ordering.
    selected = [item for _, item in ranked[:limit]]
    selected_ids = {item.id for item in selected}
    for item in candidates:
        if len(selected) >= limit:
            break
        if item.id not in selected_ids:
            selected.append(item)
            selected_ids.add(item.id)
    return selected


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
    chunks = _project_chunks(db, user_id, project_id, document_id)
    return [evidence_payload(item) for _, item in _rank_lexical(chunks, query)[:limit]]
