# API reference

FastAPI serves interactive OpenAPI docs at `/docs`. Authentication is cookie based: send `medha_session` automatically by using same-site requests or browser requests with credentials enabled. The token expires after 12 hours.

## Authentication

| Method | Path | Description |
| --- | --- | --- |
| GET | `/api/auth/consent-notice` | Get the current plain-language signup notice and version. |
| POST | `/api/auth/register` | Create a personal Free account and set its session cookie. Send `email`, a password of at least 10 characters, `consent: true` and the displayed `consent_version`. |
| POST | `/api/auth/login` | Verify credentials and set session cookie. |
| POST | `/api/auth/logout` | Clear session cookie. |
| GET | `/api/auth/me` | Return current account. |

## Lab and enterprise membership

| Method | Path | Access |
| --- | --- | --- |
| GET | `/api/workspaces` | Returns the signed-in account’s memberships and its session-bound CSRF token. |
| POST | `/api/workspaces/{id}/invitations` | Owner supplies the recipient’s email. Returns a single-use secret for private delivery. Reissuing rotates the secret. |
| DELETE | `/api/workspaces/{id}/invitations` | Owner supplies the recipient’s email to revoke a pending invitation. |
| POST | `/api/workspaces/join` | The recipient supplies the secret in the JSON `token` field after signing in. |

Workspace mutations require the `X-CSRF-Token` header. A pending invitation reserves a seat for seven days. Personal project files, memories and conversations stay scoped to their creator.

## Workspace

| Method | Path | Description |
| --- | --- | --- |
| GET | `/api/models` | Configured provider and model registry. Requires login. |
| GET | `/api/conversations?q=&project_id=&limit=&offset=` | List the signed-in user's conversations. |
| POST | `/api/conversations` | Create a conversation. Accepts `title`, `project_id`, `mode`, `model_name`. |
| GET/PATCH/DELETE | `/api/conversations/{id}` | Read, rename (`title`), or delete an owned conversation. |
| GET | `/api/conversations/{id}/messages` | Read persisted messages and source metadata. |
| POST | `/api/conversations/{id}/messages` | Start a streamed turn. Accepts `content`, optional `mode`, `model_name`, `search_mode` (`off`, `auto`, `always`), and `build_target`. Existing clients can also pass `web_search` as a boolean. |
| PATCH | `/api/conversations/{id}/messages/{message_id}` | Edit an owned user message. |
| POST | `/api/conversations/{id}/messages/{message_id}/resend` | Remove later turns and regenerate from an edited user message. |
| POST | `/api/conversations/{id}/messages/{message_id}/regenerate` | Regenerate an assistant response to the preceding user message. |
| GET/POST | `/api/projects` | List or create project workspace. |
| PATCH/DELETE | `/api/projects/{id}` | Update or delete an owned project. |
| GET/POST | `/api/projects/{id}/documents` | List or upload a project file as multipart field `file`. |
| DELETE | `/api/projects/{id}/documents/{document_id}` | Delete an owned project file and its chunks. |
| GET/POST | `/api/memories` | List or create user/project memory. |
| DELETE | `/api/memories/{id}` | Delete an owned memory. |
| GET | `/health/live`, `/healthz` | Process liveness. |
| GET | `/health/ready` | Database readiness for the model-free workspace. |
| GET | `/readyz` | Chat readiness. Returns 200 when the database is reachable and the default model is registered upstream or loaded natively, otherwise 503. The public response contains only status labels. |

## Streaming

The message endpoint returns `text/event-stream` frames. Each frame is `data: {json}\n\n` and contains one of:

- `{"delta":"..."}` for generated text.
- `{"done":true,"message_id":"...","model":"...","sources":[...]}` after the assistant message is persisted.
- `{"error":"..."}` if the provider fails. The user message remains in history; no fake assistant answer is stored.

New source-backed answers cite `[n]`. Each used source carries its turn-local `n`, title, URL, text snapshot, source kind and UTC retrieval time. Publications include authors, venue and date where available. A project citation has an owner-checked API URL and a `reader_path` for the exact passage. Source IDs may have gaps. A stored legacy answer keeps its original text and links.

Public search defaults to off for send, resend and regenerate. Explicit `web_search: false` takes precedence. Auto uses the factual/recency router. Always searches on that turn. Public lookups receive only the current question or its publication topic. Research uses the configured Brave/SearXNG/Wikipedia chain, technical references and scholarly discovery. A request to find papers uses scholarly catalogues and arXiv. The server returns an abstention if it cannot verify a matching publication.

Questions recognized as asking for a private observation, such as a measurement from the user's unpublished lab notebook, use evidence from the active project in every chat mode. These questions bypass public search even when set to Always. Nivaru abstains when the project contains no supporting passage.

Ordinary chat streams deltas immediately. For evidence-backed answers, clients receive a complete verified delta with the final SSE frame, its sources and `model_provider`. Extractive answers record `extractive` and null model-token counts. A deployment can set `MEDHA_RESEARCH_SYNTHESIS=true` after evaluating its model. The server checks references before displaying the draft and falls back to stored excerpts on an invalid or missing citation, provider failure or timeout. A valid identifier establishes where to check a claim; factual entailment requires separate evaluation.

## Modes

`code`, `research`, `architecture`, and `engineering` each use different model instructions. Retrieval includes only the active project's files, plus matching user-level and active-project memories. A conversation without an active project does not pull documents from other projects.

## Scientific catalogues

Signed-in `POST /api/papers/search` accepts `query` (2–300 characters), optional `limit` (1–20, default 12) and optional strict boolean `pubmed` (default false). PubMed requires operator enablement. Inspect the `providers` map for `ok`, `disabled` or `unavailable` per catalogue. Results preserve `published`, `publication_type`, `publication_date_conflict`, `retrieved_at` and the zero-based `abstract_source_index` into `sources`. Saved snapshots and RIS downloads remain scoped to the owning project. A legacy entry whose links all fail current checks can have an empty source list on read. New saves require a valid source.

In Research, “Find PubMed papers on …” with web search enabled requests PubMed alone. An empty catalogue produces an abstention. Web Off, disabled configuration, malformed topic length or a provider failure produces a local notice. A recognized private query is rejected with 422. See [scientific source discovery](SCIENTIFIC_SEARCH.md).

## Unified research and computational additions

Every endpoint below requires the authenticated owner's project. The OpenAPI schema at `/docs` describes request bodies.

- `GET /api/capabilities`, `GET /api/activity`: honest feature/model status and private metadata-only event history.
- `POST /api/models/verify`: explicitly load and inspect a native checkpoint (no quality certification).
- `GET /api/projects/{project_id}/documents/{document_id}/original` and `/preview?page=N`: retained original and page-aware preview.
- `PATCH .../documents/{document_id}/provenance`: source URL and owner-provided rights label.
- `POST .../research/search`: local or explicitly opted-in hybrid search with fallback/coverage diagnostics.
- `POST/GET .../research/reports`, `GET .../research/reports/{report_id}` and `/export`: persisted extractive reports and exact source snapshots.
- `GET /api/tools`, `POST/GET /api/projects/{project_id}/runs`: bounded tool catalog and immutable run creation/listing.
- `POST .../runs/{id}/approve`, `/execute`, `/replay`: explicit hash approval, bounded computation and new reviewable replay.
- `GET .../runs/{id}/report`, `GET .../runs/compare?left=...&right=...`: owner-only records and numerical comparison.
- `GET /api/studio/templates`, `POST/GET /api/studio/projects/{project_id}/apps`, `GET /api/studio/apps/{id}`: template-created source artifacts.
- `PATCH .../apps/{id}/files`, `POST .../apps/{id}/restore`, `GET .../apps/{id}/export` and `/preview`: optimistic file revisions, restore, source ZIP and restricted static preview.

Semantic indexing requires `use_semantic=true` in an upload's multipart form. Default uploads never send extracted text to an embedding provider. API route paths retain compatibility with the existing workspace; the application and tool/report schema versions are separately recorded.

## Signed-in conversation context

`GET /api/conversations/{id}/context` returns `enabled`, `summary` and `attachments`. The summary is null or an object with `version`, `turns`, `lines` and `updated_at`. Each verified attachment includes `message_id`, `document_id`, `filename`, one-based `chunk`, optional `page`, `source_number` and the full passage's `sha256`. Readers must still pass current project authorization. The result covers at most the latest 100 linked citations.

`PATCH /api/conversations/{id}/context` accepts exactly `{"enabled":false}` or `{"enabled":true}` and returns the same view. Disabling erases the derived selection. Enabling starts a fresh window. Both calls require an authenticated owner. Another account receives 404. A competing change can return 409. A turn that loses its claim or its document during streaming has an error event and no completed reply.

Chat completion events and stored messages include `summary_used` and `memory_count`. They indicate whether the accepted model reply's prompt included an older-turn extract and how many saved memory records fit. Extractive fallback and explicit save acknowledgements report false and zero. The private NDJSON export contains these fields and each conversation's context view. See [conversation context](CONVERSATION_CONTEXT.md).
