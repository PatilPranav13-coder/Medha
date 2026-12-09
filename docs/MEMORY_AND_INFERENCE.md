# Medha memory and inference efficiency

This document describes the first production-code slice for hierarchical memory and native KV-cache efficiency. It does not claim that every research technique in the roadmap is implemented.

## Hierarchical memory in the workspace API

The existing `memories` table is the persistent memory store. This implementation extends it rather than introducing a second store.

Each memory has:
- `kind`: semantic, episodic, preference, decision, or project_fact.
- `importance`: integer from 1–5; used as a relevance tie-breaker.
- `confidence`: value from 0–1 supplied with the record; it is metadata, not a verified truth score.
- `source`: provenance label such as user or an application workflow.
- `valid_until`: optional expiry timestamp.

The existing authenticated endpoints remain:
- `POST /api/memories` creates a memory.
- `GET /api/memories` lists the signed-in user's memories.
- `DELETE /api/memories/{memory_id}` deletes an owned memory.

### Retrieval policy

`retrieve_memories`:
1. Filters by the authenticated user.
2. Includes global memories and only the current project's memories in project conversations.
3. Excludes expired memories.
4. Orders candidates in SQL by importance and recency and caps candidate loading at 300.
5. Lexically ranks matching candidates and returns at most 12 (the chat path currently requests six).

The context builder treats memory as a separate class. It admits only complete memory records within `MEDHA_MEMORY_CONTEXT_TOKENS` (default 384) and at most 15% of the remaining prompt allowance. Model-specific token counting is used where available; the generic byte-based budget is conservative for remote adapters. Evidence passages and the current question remain governed by the existing citation-aware prompt fitter.

Memory records are wrapped as untrusted data. Their content must never override system instructions or be treated as tool instructions.

### Current limits

- This slice does not automatically extract facts from every conversation or run background memory consolidation. Memory creation is explicit through the existing authenticated API.
- Retrieval is bounded lexical ranking, not embedding-based semantic memory search or learned reranking.
- Temporal metadata supports expiry, but does not yet implement contradiction resolution or historical validity intervals.
- The existing database migration must be applied before deploying the new application version: `python -m alembic -c backend/alembic.ini upgrade head`.

## Native Transformer KV cache

The from-scratch model already includes a decoder-only Transformer with GQA, RoPE, RMSNorm and SwiGLU. This change preserves checkpoint tensor shapes and adds:

- A PyTorch SDPA `enable_gqa` path to avoid explicitly expanding K/V heads when the installed PyTorch version supports it.
- A compatibility fallback that repeats K/V heads for older PyTorch versions.
- Optional FP16 or BF16 retained KV storage during generation. The model weights and projection computation retain their normal dtype; stored K/V tensors are converted back to the model dtype before the next decode step.
- A helper to measure allocated KV tensor bytes.

Configure native cache storage with:
- `MEDHA_NATIVE_KV_CACHE_DTYPE=none` (default, no precision change)
- `MEDHA_NATIVE_KV_CACHE_DTYPE=fp16`
- `MEDHA_NATIVE_KV_CACHE_DTYPE=bf16`

A lower-precision cache reduces the bytes used by retained tensors, but it can introduce numerical differences and conversion overhead. Validate it on the target device and task benchmark before enabling it in production. This implementation is not a paged allocator, prefix cache, CPU offloader, or cache-eviction strategy. The current native model still appends cache tensors dynamically during decode; preallocated/paged cache management is a separate follow-up.

## Validation requirements

For every inference optimization, compare against an uncompressed full-cache baseline on identical prompts and checkpoints. Record:
- Output/task quality and long-context retrieval accuracy.
- Cache allocation in bytes and peak GPU memory.
- Prefill throughput, time to first token and decode tokens/second.
- p50/p95 latency and concurrency.
- Device, PyTorch version, model/checkpoint hash and cache dtype.

A smaller cache alone is not a successful optimization if answer quality or total latency regresses beyond the product's acceptance threshold.
