# API reference

FastAPI serves interactive OpenAPI docs at `/docs`. Authentication is cookie based: send `medha_session` automatically by using same-site requests or browser requests with credentials enabled. The token expires after 12 hours.

## Paper and dataset reproduction

These routes require the same authenticated, owner-scoped, rate-limited agent
dependency and default-off `MEDHA_AGENT_ENABLED` flag. Creating a run also requires
the sandbox flag, an explicitly selected permitted profile and required operator
tool grants. Uploads continue to use the existing project document endpoint.

| Method | Path | Description |
| --- | --- | --- |
| GET | `/api/reproductions/config` | Supported methods, CSV byte limit, required tool names and sandbox configuration state. |
| GET | `/api/reproductions/projects/{project_id}/documents/{document_id}?offset=` | Owned CSV columns or a bounded page of stored paper passages. |
| POST | `/api/reproductions` | Atomically freeze source/target contract and queue an agent run. Never executes generated code in the API. |
| GET | `/api/reproductions?project_id=&limit=&offset=` | List only the owner's reproduction runs. |
| GET | `/api/reproductions/{run_id}` | Run, source contract summary, publication state and checked structured results. |
| POST | `/api/reproductions/{run_id}/publish` | Idempotently archive currently verified workspace receipts, report, plot and a Studio revision. |
| GET | `/api/reproductions/{run_id}/report` | Authenticated Markdown download; stopped unpublished runs return an explicitly partial report. |
| GET | `/api/reproductions/{run_id}/export` | Authenticated deterministic ZIP; requires complete current checks and publication. |

Creation takes `project_id`, `paper_document_id`, `dataset_document_id`,
`passage_id`, an exact `quote`, `goal`, `method`, selected `column` or
`x_column`/`y_column`, matching `input_units`, `target` (`metric`, `value`,
`absolute_tolerance`), `profile_id` and optional agent `bounds`. Sources are
retained UTF-8 CSV (at most 8 KiB) and PDF/text/Markdown with an extractable paper
passage. Methods are `csv_summary` and `linear_regression` with an intercept.

Use the existing `/api/agent/runs/{run_id}/events` and
`cancel|pause|resume|approve` endpoints for progress and controls. Generic approval
also preserves the reproduction's mandatory checks. Publication never accepts
model-written verification badges: it checks stored proof, exact source/test
hashes and complete current sandbox file-read receipts. A correct computation
can produce `result.comparison.status="different"`; agreement alone does not
prove scientific reproduction. See [the workflow guide](REPRODUCTION_WORKFLOW.md).

## Authentication

| Method | Path | Description |
| --- | --- | --- |
| POST | `/api/auth/register` | Create account (`email`, `password`, minimum 10 characters) and set session cookie. |
| POST | `/api/auth/login` | Verify credentials and set session cookie. |
| POST | `/api/auth/logout` | Clear session cookie. |
| GET | `/api/auth/me` | Return current account. |

## Workspace

| Method | Path | Description |
| --- | --- | --- |
| GET | `/api/models` | Configured provider and model registry. Requires login. |
| GET | `/api/conversations?q=&project_id=&limit=&offset=` | List the signed-in user's conversations. |
| POST | `/api/conversations` | Create a conversation. Accepts `title`, `project_id`, `mode`, `model_name`. |
| GET/PATCH/DELETE | `/api/conversations/{id}` | Read, rename (`title`), or delete an owned conversation. |
| GET | `/api/conversations/{id}/messages` | Read persisted messages and source metadata. |
| POST | `/api/conversations/{id}/messages` | Start a streamed turn. Accepts `content`, optional `mode`, `model_name`, `web_search`, and `build_target` (`auto`, `apple`, `android`, `windows`, or `cross_platform`). |
| PATCH | `/api/conversations/{id}/messages/{message_id}` | Edit an owned user message. |
| POST | `/api/conversations/{id}/messages/{message_id}/resend` | Remove later turns and regenerate from an edited user message. |
| POST | `/api/conversations/{id}/messages/{message_id}/regenerate` | Regenerate an assistant response to the preceding user message. |
| GET/POST | `/api/projects` | List or create project workspace. |
| PATCH/DELETE | `/api/projects/{id}` | Update or delete an owned project. |
| GET/POST | `/api/projects/{id}/documents` | List or upload a project file as multipart field `file`. |
| DELETE | `/api/projects/{id}/documents/{document_id}` | Delete an owned project file and its chunks. |
| GET/POST | `/api/memories` | List or create user/project memory. |
| DELETE | `/api/memories/{id}` | Delete an owned memory. |
| GET | `/health/live`, `/health/ready` | Liveness and database readiness checks. |

## Streaming

The message endpoint returns `text/event-stream` frames. Each frame is `data: {json}\n\n` and contains one of:

- `{"delta":"..."}` for generated text.
- `{"done":true,"message_id":"...","model":"...","sources":[...]}` after the assistant message is persisted.
- `{"error":"..."}` if the provider fails. The user message remains in history; no fake assistant answer is stored.

Sources include `title`, `url`, `snippet`, `kind`, and optional attribution/academic metadata. Project file citations use `document://` links to the source document/chunk. Public search is opt-in per message and sends that message's prompt to MDN, Microsoft Learn, Stack Exchange, and (in Research mode) Crossref.

## Modes

`code`, `research`, `architecture`, and `engineering` each use different model instructions. Retrieval includes only the active project's files, plus matching user-level and active-project memories. A conversation without an active project does not pull documents from other projects.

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
