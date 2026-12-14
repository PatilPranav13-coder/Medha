from __future__ import annotations

import re
import math
from hashlib import sha256
import unicodedata
from collections import Counter
from urllib.parse import urlencode

from sqlalchemy import or_, select, tuple_
from sqlalchemy.orm import Session, selectinload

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


def _project_chunks(
    db: Session, user_id: str, project_id: str, document_id: str | None = None,
) -> list[DocumentChunk]:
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
        raise ValueError("The project exceeds the current evidence search limit of 5,000 passages.")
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
    frequencies = {term: sum(term in counter for counter in counters) for term in terms}
    ranked = []
    # BM25 rewards distinctive terms and avoids favouring large repeated passages.
    for item, counter, length in zip(chunks, counters, lengths):
        score = 0.0
        for term in terms:
            count = counter[term]
            if count:
                idf = math.log(1 + (len(chunks) - frequencies[term] + 0.5) / (frequencies[term] + 0.5))
                score += idf * count * 2.2 / (count + 1.2 * (0.25 + 0.75 * length / average))
        if score > 0:
            ranked.append((score, item))
    return sorted(ranked, key=lambda row: (-row[0], row[1].document_id, row[1].chunk_index))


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


async def search_evidence(
    db: Session, user_id: str, project_id: str, query: str, *, use_semantic: bool = False, limit: int = 8,
) -> dict:
    chunks = _project_chunks(db, user_id, project_id)
    lexical = _rank_lexical(chunks, query)
    semantic: list[tuple[float, DocumentChunk]] = []
    fallback = None
    eligible = [item for item in chunks if item.embedding is not None and
                item.embedding_model == settings.embedding_model and settings.embedding_model]
    if use_semantic:
        if not eligible:
            fallback = "No passages have embeddings for the configured model; using local keyword search."
        else:
            # This read-only search has loaded each chunk and its document. A
            # slow embedding provider should never occupy a database connection.
            db.close()
            vectors = await embed_texts([query])
            if len(vectors) != 1:
                fallback = "The embedding provider is unavailable; using local keyword search."
            else:
                for item in eligible:
                    similarity = _cosine(vectors[0], list(item.embedding))
                    # This is a retrieval threshold, never a confidence in a scientific claim.
                    if similarity is not None and similarity >= 0.2:
                        semantic.append((similarity, item))
                semantic.sort(key=lambda row: (-row[0], row[1].document_id, row[1].chunk_index))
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
                           *, use_semantic: bool = True) -> list[dict[str, str]]:
    if not project_id:
        return []
    results = await search_evidence(db, user_id, project_id, query, use_semantic=use_semantic, limit=limit)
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
    current = {(doc, index, content, page, name) for doc, index, content, page, name in rows}
    return [
        {"title": item["filename"] + (f" · page {item['page']}" if item["page"] else ""),
         "url": f"/api/projects/{project_id}/research/citations/{item['document_id']}/{item['chunk']}",
         "reader_path": "/papers/reader?" + urlencode({"project": project_id, "document": item["document_id"],
                                                       "chunk": item["chunk"], "page": item["page"] or 1}),
         "document_id": item["document_id"],
         "passage_sha256": sha256(item["passage"].encode("utf-8")).hexdigest(),
         "snippet": item["passage"]}
        for item in hits
        if (item["document_id"], item["chunk"] - 1, item["passage"], item["page"], item["filename"]) in current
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
    chunks = _project_chunks(db, user_id, project_id, document_id)
    return [evidence_payload(item) for _, item in _rank_lexical(chunks, query)[:limit]]
