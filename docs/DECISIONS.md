# Launch decisions

## 2026-11-27 — Rebuild the missing model refactor foundation locally

The connected GitHub default branch returned 404 for `medha_local_llm/tokenizer.py`; the local checkout also lacked that file and the model test directory. The user explicitly directed that missing pieces be built. A dependency-free byte-level BPE tokenizer, version-2 checkpoint support, and tests are being reconstructed locally. This is an experimental research path only; it is not a production brain and its weights are not retrained here.

## 2026-11-27 — Keep the production brain configurable

The product decision is a local open-weights model served through an OpenAI-compatible endpoint. The owner chooses the exact model, licence and quantisation after measurement. The app does not set a model tag or download weights automatically.

## 2026-11-27 — Use same-origin APIs and one app worker

The Medha OS page and API are served by FastAPI from one origin. This avoids a broad CORS policy and lets cookie plus CSRF checks protect mutations. SQLite and in-memory rate/generation controls require a single worker at launch.

## 2026-11-27 — Remove the placeholder frontend after parity

The root Medha OS client now uses the production auth and chat APIs, and the ASGI suite verifies that `/` serves it and exercises signup, streamed chat, conversation history, edit/regenerate, feedback, export, and account deletion. The older standalone `frontend/` echo demo was removed after that parity check so there is one chat client to maintain.

## 2026-11-27 — Use a provider chain with an extractive search floor

Brave and SearXNG are used when configured, with Wikipedia as the no-key last fallback. Auto mode searches checkable or current factual questions and skips small talk, assistant identity, and ordinary code-help prompts. Extractive source sentences are always available; model synthesis remains disabled unless the selected OpenAI-compatible brain is explicitly marked capable. Search text is bounded and encoded as untrusted data, and invalid citations fall back to extractive output. Live network behavior remains unverified; all tests use fixture transports.

## 2026-11-27 — Keep capability claims pending a real model run

The 210-task suite and serving benchmark are local measurement tools. A stub run is only harness validation, so the production thresholds and the ChatGPT Nov 2022 comparison remain pending until the owner selects a model and runs the suite on target hardware. The system prompt is not tuned from stub scores because that would not measure production-model behavior.

## 2026-11-27 — Use small single-worker safety controls

Request-size, IP/user token-bucket, conversation-length and generation limits run in the app process. Their in-memory state requires the documented single-worker launch configuration. Crisis and severe-harm checks are deterministic short-circuits, and untrusted search/file text uses one bounded wrapper for both current and future file Q&A.

## 2026-11-27 — Keep CI lint within the launch code boundary

CI runs Ruff's correctness-focused rules over the launch app, search, safety, model, evaluation, and operational scripts. The independently maintained `backend/medha_data_factory/` pipeline is excluded because the launch brief explicitly keeps it out of scope.

## 2026-11-27 — Version consent and minimize operational events

Signup requires the current plain-language notice version and stores it in the same SQLite transaction as account creation. Operational events contain metadata only and default to 30-day retention. Legal files are drafts; commencement dates and notification duties remain owner/legal verification items.

## 2026-11-27 — Keep memory explicit and uploaded files bounded

Only a direct “remember that …” request or the memory manager creates a long-term memory; normal chat is not mined for personal facts. Memory and file chunks use the shared local BM25 ranker. Uploaded files are stored under `MEDHA_UPLOAD_DIR` outside the static web root, with a 5 MiB per-file limit, 25 MiB per-user quota, 200-page PDF cap, and no OCR. Extracted file text is always wrapped as untrusted data, and extractive answers cite the matching file chunk.

## Unified research workspace

- Choose the already-built Next.js/FastAPI/PostgreSQL application from Medha 2.0 as the canonical product. Preserve the model research, data acquisition and evaluation packages from main/integration; historical application implementations are not default entrypoints.
- Retain the README ambition while documenting each delivered capability and remaining gate in IMPLEMENTATION_STATUS.md.
- Use private local-volume original storage initially. Hash every uploaded source; authorize every read by project ownership. S3 and background ingestion remain separate integrations.
- Default embeddings to local-only lexical use unless explicitly opted in. Keep file/embedding identity and project memory boundaries intact.
- Deliver source-extractive reports and bounded deterministic computational tools that can be tested independently. General autonomous science is not inferred from passing software tests.
- Expose a versioned, fixed Studio template rather than claim that a deterministic scaffold can implement arbitrary requests. No user-edited source is executed in the main application.
- Model inference records exact native checkpoint identity from the generation result. A loaded checkpoint is not promoted to scientifically evaluated status.
- Do not automatically convert the incompatible old launch database. Require a separate backup/export/import process if real deployment data needs migration.

## 2 December 2026 · Bounded engineering data pilot

The first release uses four CC BY 4.0 publisher paragraphs from two catalogue-approved books. The unit of selection is a reviewed paragraph digest and its attribution. Books own their partitions. Generated task families own their variants and evaluation data has priority during deduplication. Training generators receive no held-out answers. Curriculum coverage entries describe targets and require evidence before they count as achieved. A generated response remains synthetic after human review. A deterministic pass cannot stand in for the required factuality, safety and human reviews. Only approved pretraining exports feed the native preparation smoke check. Keep the first 10,000-example milestone quality-gated.

The cloud worker reported unavailable cgroup memory, swap, CPU and PID controls. The factory checks daemon capabilities before executing candidate code and records unavailable verification. Explicitly simulating a tool outcome creates a simulated trajectory. It does not establish that a remote tool ran.

The terabyte pool counts checksum-verified source bytes and records derived exports separately. Large numerical datasets stay in release assets or on their scientific archives. The repository carries the source pins and replay commands. [Scientific collection](../datasets/science_pool_v2/README.md)
