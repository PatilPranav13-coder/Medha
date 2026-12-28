from __future__ import annotations

import asyncio
import heapq
import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from hashlib import sha256
from typing import TypeVar
from urllib.parse import urlencode

from sqlalchemy import ColumnElement, Row, Select, func, or_, select, tuple_
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.models import Document, DocumentChunk, Memory, Project, utc_now
from app.core.config import settings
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


class EvidenceMismatch(ValueError):
    """A project passage and its parent disagree about ownership."""


_T = TypeVar("_T")


@dataclass(frozen=True)
class _Corpus:
    size: int
    eligible: int
    average: float
    idf: dict[str, float]


def _scope(user_id: str, project_id: str, document_id: str | None = None) -> Select:
    # Never fetch document bodies or page vectors just to compute term frequencies.
    statement = (
        select(DocumentChunk.content)
        .join(Document, Document.id == DocumentChunk.document_id)
        .join(Project, Project.id == DocumentChunk.project_id)
        .where(Project.user_id == user_id, DocumentChunk.user_id == user_id,
               DocumentChunk.project_id == project_id)
        .execution_options(yield_per=128)
    )
    if document_id is not None:
        statement = statement.where(DocumentChunk.document_id == document_id)
    return statement


def _has_vector(db: Session) -> ColumnElement[bool]:
    # SQLite JSON null is distinct from SQL NULL. Count actual vectors on both
    # backends without transferring them during ordinary keyword searches.
    return (func.json_type(DocumentChunk.embedding) == "array"
               if db.get_bind().dialect.name == "sqlite" else DocumentChunk.embedding.is_not(None))


def _statistics(db: Session, scope: Select, user_id: str, project_id: str, query: str) -> _Corpus:
    # BM25's length and document frequencies belong to the entire authorized
    # collection. Computing them independently per page changes the ranking.
    terms = _terms(query)
    for stop in _EVIDENCE_STOP:
        terms.pop(stop, None)
    frequency: Counter[str] = Counter()
    size = eligible = total_length = 0
    statement = scope.add_columns(Document.user_id, Document.project_id, DocumentChunk.embedding_model, _has_vector(db))
    with db.execute(statement) as rows:
        for content, owner, project, model, embedded in rows:
            if owner != user_id or project != project_id:
                raise EvidenceMismatch("evidence_integrity_error")
            size += 1
            if embedded and model and model == settings.embedding_model:
                eligible += 1
            if terms:
                words = _terms(content)
                total_length += sum(words.values())
                frequency.update(words.keys() & terms.keys())
    weights = {word: math.log(1 + (size - frequency[word] + 0.5) / (frequency[word] + 0.5))
               for word in terms if frequency[word]}
    return _Corpus(size, eligible, total_length / max(1, size) or 1.0, weights)


def _rank(
    db: Session, scope: Select, corpus: _Corpus, limit: int, vector: list[float] | None = None,
) -> list[tuple[float, Row]]:
    if limit < 1 or (vector is None and not corpus.idf):
        return []
    # Repeat ownership checks because READ COMMITTED can see edits between
    # the frequency pass and the ranking pass.
    statement = scope.add_columns(
        DocumentChunk.id, DocumentChunk.document_id, DocumentChunk.chunk_index,
        DocumentChunk.page_number, Document.filename,
    ).where(Document.user_id == DocumentChunk.user_id, Document.project_id == DocumentChunk.project_id)
    if vector is not None:
        statement = statement.add_columns(DocumentChunk.embedding).where(
            DocumentChunk.embedding_model == settings.embedding_model,
            DocumentChunk.embedding.is_not(None),
        )

    def candidates() -> Iterator[tuple[float, Row]]:
        with db.execute(statement) as rows:
            for row in rows:
                if vector is not None:
                    similarity = _cosine(vector, list(row.embedding)) if row.embedding is not None else None
                    if similarity is not None and similarity >= 0.2:
                        yield similarity, row
                    continue
                words = _terms(row.content)
                adjustment = 1.2 * (0.25 + 0.75 * sum(words.values()) / corpus.average)
                score = sum(weight * words[word] * 2.2 / (words[word] + adjustment)
                            for word, weight in corpus.idf.items() if words[word])
                if score > 0:
                    yield score, row

    # Keep only the requested hits. A stable final key resolves equal scores
    # independently of driver fetch order, including ties across batches.
    return heapq.nsmallest(limit, candidates(),
                           key=lambda hit: (-hit[0], hit[1].document_id, hit[1].chunk_index, hit[1].id))


def _passage(row: Row) -> dict:
    return {"document_id": row.document_id, "filename": row.filename, "page": row.page_number,
            "chunk": row.chunk_index + 1, "passage": row.content}


def _cosine(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right) or not left:
        return None
    try:
        if not all(math.isfinite(value) for value in [*left, *right]):
            return None
        numerator = sum(a * b for a, b in zip(left, right))
        denominator = math.sqrt(sum(a * a for a in left) * sum(b * b for b in right))
        return numerator / denominator if denominator else None
    except (ValueError, TypeError):
        return None


async def _in_worker(operation: Callable[..., _T], *args: object) -> _T:
    # Do not give the request session back to FastAPI while a worker is
    # still using it. No other operation can use this session in parallel.
    job = asyncio.create_task(run_in_threadpool(operation, *args))
    try:
        return await asyncio.shield(job)
    except asyncio.CancelledError:
        await job
        raise


def _vector_snapshot(db: Session, scope: Select, user_id: str, project_id: str) -> bytes | None:
    # A text edit during the provider call can leave a vector pointing to a
    # different sentence. Retain one digest, never a copy of the collection.
    statement = scope.add_columns(DocumentChunk.id).where(
        Document.user_id == user_id, Document.project_id == project_id,
        DocumentChunk.embedding_model == settings.embedding_model, _has_vector(db),
    ).order_by(DocumentChunk.id)
    digest = sha256()
    found = False
    with db.execute(statement) as rows:
        for content, row_id in rows:
            found = True
            digest.update(sha256(row_id.encode("utf-8")).digest())
            digest.update(sha256(content.encode("utf-8")).digest())
    return digest.digest() if found else None


async def search_evidence(
    db: Session, user_id: str, project_id: str, query: str, *, use_semantic: bool = False, limit: int = 8,
) -> dict:
    scope = _scope(user_id, project_id)
    vector = snapshot = None
    # Only an authorized, usable vector permits sending a query for embedding.
    # Do not carry passages or term frequencies across an external await.
    if use_semantic and settings.embedding_model:
        snapshot = await _in_worker(_vector_snapshot, db, scope, user_id, project_id)
        if snapshot is not None:
            db.close()
            try:
                async with asyncio.timeout(1.5):
                    vectors = await embed_texts([query])
                if len(vectors) == 1 and vectors[0]:
                    vector = vectors[0]
            except TimeoutError:
                pass
    return await _in_worker(
        _search_project, db, scope, user_id, project_id, query, use_semantic, limit, vector, snapshot,
    )


def _search_project(db: Session, scope: Select, user_id: str, project_id: str, query: str,
                    use_semantic: bool, limit: int, vector: list[float] | None, snapshot: bytes | None) -> dict:
    corpus = _statistics(db, scope, user_id, project_id, query)
    fallback = None
    if use_semantic and not corpus.eligible:
        fallback = "No passages have embeddings for the configured model; using local keyword search."
        vector = None
    elif use_semantic and vector is None:
        fallback = "The embedding provider is unavailable; using local keyword search."
    elif vector is not None and snapshot != _vector_snapshot(db, scope, user_id, project_id):
        fallback = "The indexed passages changed during retrieval. Using current keyword matches."
        vector = None
    lexical = _rank(db, scope, corpus, 64 if vector is not None else limit)
    if vector is not None:
        semantic = _rank(db, scope, corpus, 64, vector)
        scores: dict[str, float] = {}
        by_id: dict[str, Row] = {}
        for ranking in (lexical, semantic):
            for rank, (_, item) in enumerate(ranking[:64], 1):
                scores[item.id] = scores.get(item.id, 0) + 1 / (60 + rank)
                by_id[item.id] = item
        ranked = sorted(scores, key=lambda item_id: (-scores[item_id], item_id))[:limit]
        passages = [dict(_passage(by_id[item_id]), score=round(scores[item_id], 8)) for item_id in ranked]
        method = "hybrid_bm25_cosine_rrf"
    else:
        passages = [dict(_passage(item), score=round(score, 8)) for score, item in lexical[:limit]]
        method = "local_bm25"
    return {"query": query, "method": method, "fallback_reason": fallback, "passages": passages,
            "indexed_passages": corpus.size, "semantic_passages": corpus.eligible,
            "embedding_model": settings.embedding_model if method.startswith("hybrid") else None}


def passage_fingerprint(content: str, filename: str, page: int | None) -> str:
    """Bind the exact passage and its original label without retaining private text."""
    fields = json.dumps([filename, page, content], ensure_ascii=False, separators=(",", ":"))
    return sha256(fields.encode("utf-8")).hexdigest()


async def retrieve_context(db: Session, user_id: str, project_id: str | None, query: str, limit: int = 5,
                           *, use_semantic: bool = True, pin: bool = False) -> list[dict[str, str]]:
    if not project_id:
        return []
    try:
        results = await search_evidence(db, user_id, project_id, query, use_semantic=use_semantic, limit=limit)
    except EvidenceMismatch:
        return []
    hits = results["passages"]
    if not hits:
        return []
    # A semantic search can release the connection while awaiting embeddings.
    # Revalidate both sides of each citation before it becomes model input.
    positions = [(hit["document_id"], hit["chunk"] - 1) for hit in hits]
    rows = db.execute(select(DocumentChunk.document_id, DocumentChunk.chunk_index, DocumentChunk.content,
                             DocumentChunk.page_number, Document.filename)
        .join(Document, Document.id == DocumentChunk.document_id)
        .join(Project, Project.id == Document.project_id)
        .where(Project.user_id == user_id, Document.user_id == user_id, Document.project_id == project_id,
               DocumentChunk.user_id == user_id, DocumentChunk.project_id == project_id,
               tuple_(DocumentChunk.document_id, DocumentChunk.chunk_index).in_(positions)))
    current = list(rows)
    counts = Counter((row.document_id, row.chunk_index) for row in current)
    return [
        {"title": item["filename"] + (f" · page {item['page']}" if item["page"] else ""),
         "url": f"/api/projects/{project_id}/research/citations/{item['document_id']}/{item['chunk']}",
         "reader_path": "/papers/reader?" + urlencode({"project": project_id, "document": item["document_id"],
                                                       "chunk": item["chunk"], "page": item["page"] or 1}),
         "document_id": item["document_id"],
         "passage_sha256": sha256(item["passage"].encode("utf-8")).hexdigest(),
         **({"preview_sha256": passage_fingerprint(item["passage"], item["filename"], item["page"])} if pin else {}),
         "snippet": item["passage"]}
        for item in hits
        if counts[item["document_id"], item["chunk"] - 1] == 1
        and (item["document_id"], item["chunk"] - 1, item["passage"], item["page"], item["filename"]) in current
    ]


def retrieve_memories(db: Session, user_id: str, project_id: str | None, query: str, limit: int = 6, query_embedding: list[float] | None = None) -> list[Memory]:
    return ranked_memories(db, user_id, project_id, query, limit, query_embedding)[0]


def _resolve_facts(candidates: list[Memory]) -> tuple[list[Memory], int]:
    """An old matching word must not resurrect a superseded decision."""
    winners: dict[tuple[str, str], Memory] = {}
    conflicts: set[tuple[str, str]] = set()
    independent: list[Memory] = []
    for item in candidates:
        label = " ".join(unicodedata.normalize("NFKC", item.label).casefold().split())
        # Episodes and free-form notes often share a generic title. They
        # aren't single-valued facts and can legitimately coexist.
        if (not label or label in {"note", "notes", "fact", "decision", "preference", "reference"}
                or not (item.kind in {"preference", "project_fact", "decision", "technical"}
                        or item.kind == "semantic" and label.startswith("explicit fact: "))):
            independent.append(item)
            continue
        key = item.kind, label
        prior = winners.get(key)
        if prior:
            if item.content.strip() != prior.content.strip():
                conflicts.add(key)
            if (bool(item.project_id), item.created_at, item.id) <= (
                    bool(prior.project_id), prior.created_at, prior.id):
                continue
        winners[key] = item
    kept = {item.id for item in [*independent, *winners.values()]}
    return [item for item in candidates if item.id in kept], len(conflicts)


def ranked_memories(
    db: Session, user_id: str, project_id: str | None, query: str, limit: int = 6,
    query_embedding: list[float] | None = None, *, focused: bool = False, project_only: bool = False,
) -> tuple[list[Memory], int]:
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
    if project_only:
        if not project_id:
            return [], 0
        statement = statement.where(Memory.project_id == project_id)
    elif project_id:
        statement = statement.where((Memory.project_id == project_id) | (Memory.project_id.is_(None)))
    else:
        # A general conversation must not inherit another project's research context.
        statement = statement.where(Memory.project_id.is_(None))

    # SQL-side ordering and a hard candidate cap bound DB transfer and Python ranking.
    candidates = list(db.scalars(
        statement.order_by(Memory.importance.desc(), Memory.created_at.desc(), Memory.id).limit(300)
    ).all())
    candidates, conflicts = _resolve_facts(candidates)
    query_terms = _terms(query)
    if focused:
        for word in _EVIDENCE_STOP:
            query_terms.pop(word, None)

    normalized_query = unicodedata.normalize("NFKC", query).casefold().strip()
    ranked: list[tuple[float, Memory]] = []
    for item in candidates:
        searchable = f"{item.label} {item.content}"
        lexical = _lexical_score(query_terms, searchable)
        semantic = 0.0
        if (query_embedding and item.embedding and item.embedding_model == settings.embedding_model
                and len(item.embedding) == len(query_embedding)):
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
        # The original workspace saved every project preference as a
        # semantic note. Keep that chat fallback within its own project.
        # The planner still needs a match for such untyped notes.
        standing = item.kind == "preference" or (
            item.project_id is not None and (
                item.kind in {"decision", "project_fact"} or (item.kind == "semantic" and not project_only)
            )
        )
        if focused and not standing:
            continue
        if item.id not in selected_ids:
            selected.append(item)
            selected_ids.add(item.id)
    return selected, conflicts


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
    scope = _scope(user_id, project_id, document_id)
    corpus = _statistics(db, scope, user_id, project_id, query)
    return [_passage(row) for _, row in _rank(db, scope, corpus, limit)]
