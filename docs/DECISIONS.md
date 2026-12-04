# Launch decisions

## 4 December 2026 — Public Free registration and private workspaces

Signup creates a personal Free account. The service still checks consent, the signup switch, and account capacity. Migration 005 assigns Free to existing accounts and preserves their sign-in and data. Earlier signup codes carried neither a workspace nor a recipient, so they grant no workspace access.

An operator provisions a lab or enterprise for an existing owner. The owner privately shares a single-use invitation with the intended recipient, who signs in with the matching email to accept. Issuing an invitation reserves one seat for seven days. Rotation, revocation and acceptance run in SQLite write transactions so concurrent requests respect the seat limit. Membership and personal subscription are stored separately.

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

## 2026-11-29 — Keep beta operations local and analytics aggregate-only

The owner-facing admin tool is a local `python -m medha_admin` CLI backed by the same SQLite database. It is not exposed as a public admin API beyond the aggregate counters endpoint. Feedback comments are visible only through the owner CLI; public analytics return integer counts and use no third-party trackers. The About page and model card describe beta capabilities and leave production-model scores pending until measured.

## 2026-11-29 — Measure load with isolated beta test accounts

The 50-client runner requires one throwaway account per client so the test exercises independent sessions and does not accidentally turn the per-user rate limiter into the main load constraint. Credentials stay in a private file outside Git, response bodies and account identifiers never enter the report, and the staging gate remains pending until the owner runs it against the deployed app.

## 3 December 2026 — Run the release capability checks in the existing offline workers

The Linux release job failed all ten JavaScript reference answers. Its host process applied a 256 MiB virtual address-space limit to Node startup. The launch harness now uses the Python and Node workers from main revision `7c670fd`. Docker bounds actual memory plus swap and disables network and host mounts. The evaluator keeps expected answers in the parent process. CI prepares both pinned images and requires the worker tests on every run.

## 3 December 2026 — Distinguish page footnotes from Medha's sources

A live Wikipedia answer on reaction wheels included the publisher's own footnote beside Medha's answer citations. The HTML reader omits marked bibliography superscripts and retains scientific exponents. For plain text, the extractive composer selects intact sentences without embedded numeric reference markers. Synthesis may cite only source numbers whose passages were included in its model input. The manual search command emits UTF-8 so Windows users can redirect multilingual answers and source records.

The reader now prefers an identified article body over surrounding menus. On 3 December the extractive path on this workstation handled five live Wikipedia queries. Reaction wheel took 3.55 s, Raman spectroscopy 5.86 s, finite element method 4.55 s, heat exchanger 4.19 s, and gravitational wave 3.84 s. Each returned eight sources and five citation markers. All 25 markers referred to returned sources. The nearest-rank p95 was 5.86 s. Checking marker IDs measures citation integrity. It does not establish scientific correctness or the staging latency of the production model.

## 3 December 2026 — Keep staging configuration separate

Compose forwards the application's named settings from the selected environment. The deployment previously read the project directory's `.env` inside the app service even when its operator selected `.env.staging`. App and backup now share a project-scoped image tag. Operators sharing one host can bind each Caddy instance to a separate address. Release CI renders both configurations with temporary fixture values and checks environment, image, volume and port isolation.
