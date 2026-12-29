# Nivaru architecture

```mermaid
flowchart LR
  Browser[Next.js workspace] -->|HTTP + cookie session| API[FastAPI]
  API --> DB[(PostgreSQL + pgvector)]
  API -->|streaming chat| Model[Ollama or OpenAI-compatible provider]
  API -->|optional public lookup| Sources[MDN · Microsoft Learn · Stack Exchange · Crossref]
  API --> Retrieval[Project and memory retrieval]
  Retrieval --> DB
  Route --> Recall[INT-02 project context]
  Recall --> Retrieval
  Recall --> Episodes[Project tasks, verified results and code excerpts]
  Episodes --> DB
  Recall --> Fit[Bounded untrusted context]
  Fit --> Turn
  Fit --> Planner
  Browser --> Intake[INT-01 preview and confirmation]
  Intake --> API
  API --> Route[Owner-scoped context and routing]
  Route --> Turn[Existing chat and research turns]
  Route --> Planner[App Developer planner and specialists]
  Route --> Lab[Computational Lab review]
  Turn --> Gateway[Model profiles and budgets]
  Planner --> Gateway
  Route --> DB
```

See [request routing](INTELLIGENCE.md) and [project continuity](INTELLIGENCE.md#int-02-project-continuity) for dispatch, cancellation, retrieval, validation and evidence.

## Boundaries

Public registration records a personal Free plan and versioned consent on the user. Lab and enterprise membership lives in `workspace_members`. The Next.js account menu opens `/workspaces`, where owners reserve seats and recipients redeem one-time invitations. On PostgreSQL the service serializes seat changes on the affected workspace row. Personal projects, messages, files and memories continue to authorize against their creator.

- The browser handles workspace state and renders Markdown; secrets and provider credentials remain on the backend.
- FastAPI owns authorization, validation, project/document access, and model routing.
- SQLAlchemy uses a portable SQLite dialect for tests and PostgreSQL/pgvector for deployment.
- Project uploads are extracted to text, chunked, and stored with ownership metadata. Similarity search uses pgvector when embeddings exist; otherwise the same passages are ranked lexically.
- Research and public developer search responses are preserved as message sources. Retrieved text is marked as untrusted context in the model prompt.
- The model adapter supports Ollama's streaming chat protocol and OpenAI-compatible streaming chat completions.

## Isolation and execution

Every project, document, conversation, and memory query is scoped to the authenticated user. Uploaded source files are never executed. No shell, Python evaluator, terminal, or unrestricted URL fetch is exposed to the model.

## Unified research modules

`app.api.reports` binds stored exact source passages to extractive report artifacts. `app.services.storage` retains private originals behind owner-checked endpoints. Retrieval combines BM25 and compatible model-tagged cosine vectors with reciprocal-rank fusion; an explicit reason accompanies a lexical fallback.

`app.workflows` stores immutable computational specifications, approval hashes, tool versions, checks and results. Its finite deterministic registry does not execute user code. `app.studio` stores complete template application revisions in owner-scoped artifacts and provides safe static preview plus source ZIP export.

`app.services.ai` routes Ollama, compatible HTTP and native inference. The native loader is optional, serialized and checkpoint-backed. Accounts use revocable token-digest sessions. Middleware enforces request/origin limits and writes action metadata only. Alembic 0005–0007 add original provenance, experiment records, model provenance, sessions and audit events.

The old `backend/main.py` launch app is retained for historical regression tests and deliberate data migration, not served by Compose or the canonical entrypoint. No background worker, shared Redis limiter or S3 backend is implied.


## Hierarchical memory and inference efficiency

The canonical `memories` table stores typed, importance-ranked, provenance-labelled and optionally expiring user/project memories. Retrieval is bounded to 300 SQL candidates, enforces user and project scope, excludes expired records, and returns a small lexical relevance-ranked set. The context builder assigns memories an independent configurable allowance (`MEDHA_MEMORY_CONTEXT_TOKENS`, default 384) and wraps memory text as untrusted data. See [Memory and inference efficiency](MEMORY_AND_INFERENCE.md) for configuration and limitations.

The native research Transformer already uses GQA/RoPE/RMSNorm/SwiGLU. Its serving path can optionally retain KV tensors in FP16/BF16 and uses PyTorch grouped-query SDPA when supported. This is a storage-precision experiment, not paged attention or an offloaded cache. The default remains no precision change.


## Memory capture and semantic ranking

Chat memory capture is opt-in per message: only an explicit leading "remember ..." instruction is eligible. A deterministic consolidation key is derived from preference domain, project, or fact subject. Sensitive credential-like patterns are rejected. Optional embeddings are disabled by default; when `MEDHA_MEMORY_SEMANTIC_ENABLED=true`, explicit memory text and queries are sent to the configured embedding endpoint, and retrieval combines lexical relevance with cosine similarity. See [Memory and inference efficiency](MEMORY_AND_INFERENCE.md).

## Static native KV allocation

Default-precision native generation preallocates K/V buffers per layer for the request context window and writes each decode step in place. This avoids repeated concatenation of the entire cache history. It is a per-request static allocation, not a shared paged cache or prefix cache. Reduced-precision storage remains on its existing dynamic path.
