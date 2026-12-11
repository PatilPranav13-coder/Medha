# Launch decisions

## Public identity for the native model

One CPU chat and one research deployment can use the same workspace, Conversations API and native provider. Use one public model ID for a routed bundle. Each decoder keeps its tokenizer and weights so checkpoints with different hidden dimensions remain usable. Report the local prototype and the full-size research design separately. The scientific planner and arithmetic verifier came from Medha's own research branch at `81fa72f`. [Architecture, counts and assembly](UNIFIED_NATIVE_MODEL.md)

## 4 December 2026 — Personal accounts and workspace seats on main

The Next.js client at `frontend/src` and the FastAPI app at `backend/app` share one Free registration flow. PostgreSQL migration 0008 assigns Free to existing accounts and leaves their historical consent fields empty. New accounts record the version and time of explicit consent. An operator provisions an organization and its owner privately delivers invitations. Account creation, membership and billing are separate operations. Precise seat reservation, expiry and one-time redemption use database transactions in both supported database dialects.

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

## Model readiness for the unified workspace

Use `MEDHA_REQUIRE_CHAT=true` for a deployment serving model-backed chat. Warm the default model at startup and direct its health check to `/readyz`. The public probe reads bounded registry metadata or the native checkpoint's loaded identity. This prevents repeated public requests from consuming generation capacity. Keep the database-only check for deployments serving the paper library and deterministic research tools. A compatible server controls whether it requires a bearer token. The release operator selects the tag from evaluated models.

## Cited research in the canonical chat

Research works from excerpts even without a model. Return only sources used in the final answer and persist their exact snapshots on the existing message. Keep a draft private until all its citation numbers can be resolved within this turn. Use explicit per-turn web consent, including on retries. Keep publication discovery scoped to scholarly records. arXiv entries carry the preprint label. Rate-limit arXiv across the single process and bound both the total search wait and the number of outstanding synchronous web workers. The page transport connects to a validated IP and retains the original TLS hostname and HTTP Host header on every hop. [arXiv API manual](https://info.arxiv.org/help/api/user-manual.html)

## Safety checks before external processing

Each chat mode applies the same local policy when sending or retrying a turn. A matching request bypasses retrieval and model configuration so that an unavailable provider cannot interrupt a support response or receive sensitive text. The user's private history retains the exchange, and the model context builder omits it on later turns. Retries replace saved messages in the transaction that claims the new generation, after request validation and retrieval succeed.

## Research answer relevance

Measure citation existence, exact quotation, expected concepts and abstention independently through the signed-in app. Research can now retrieve an encyclopedia introduction for a named concept alongside ordinary search hits in one request. Keep each quote attached to its source and retain the author's explanation when it spans multiple sentences. Identifier-specific questions require matching evidence. A request for a user's own recorded observation uses project documents. A request for an exact publication title requires the matching catalogue title. [MediaWiki TextExtracts](https://www.mediawiki.org/wiki/Extension:TextExtracts)

## Model capacity for signed-in accounts

Public signup and invitation-only workspace membership share the same personal chat service. Give each verified account a request budget and set a higher aggregate budget for people behind a campus or lab IP. Keep model capacity independent of signup capacity. Use one bounded first-in, first-out queue per application process and release database connections before requests wait. Reject a full queue before editing history. If the user disconnects, cancel the stream and clear its generation claim. A native decoder can stop at the next model step.

Use a larger queue explicitly for the 50-client stub experiment. Report its settings alongside the error rate and latency. Repeat with a deliberately small queue to measure overload and recovery. The production queue should be sized on the chosen hardware.

## Context for signed-in model calls

The app reserves reply space within the smaller of the configured model context and 8,192 tokens. Set `MEDHA_MODEL_CONTEXT_TOKENS` to the smallest served chat context when registering several models. Remote models default to 4,096 total and 512 output tokens. Without the server's tokenizer, budget one token per UTF-8 byte plus eight per message and 64 for the template. This conservative estimate can leave space unused, particularly for non-English text. Check the actual chat template and reported usage on the target model.

The complete current question and dated instructions are mandatory. Prefer complete passages for that question, followed by project details and memories, then fill remaining space with the newest complete exchanges. Read at most 128 history rows. If required text exceeds the budget, ordinary chat returns 422 before changing history. Research can still return cited excerpts when model synthesis cannot fit. Each draft citation must refer to evidence that reached the model.

The experimental native backend counts its own tokenizer's role markers and content exactly. When the normal instructions themselves exceed the available input window, it uses a short dated profile for ordinary dialogue and serves grounded requests from excerpts. Tiny checkpoints can still be too small for a particular question. The full conversation remains available in the workspace.

## 2026-12-09 — Validate native sharded training before a cluster run

Use the existing PyTorch dependency to shard the native decoder with FSDP2 and write distributed checkpoints. Keep the world size fixed on resume so the same step and rank always select the same training samples. Use two CPU ranks to test the real sharding and restart path before validating CUDA, mixed precision, memory and throughput on a cluster.

## Checking DC calculations in Engineering chat

Engineering chat and Lab use the same equations for one ideal ohmic resistor at steady DC. Enter two distinct positive quantities from voltage, current, resistance and power. Chat accepts prompts such as “What is the voltage across a 4.7 kΩ resistor carrying 2 mA?” and shows the substitution in SI units. The solver checks both V = IR and P = I²R to a relative tolerance of 1e-12 before displaying the result. This checks arithmetic under the stated assumption. Physical validation needs measurements.

Safety runs first. With web search set to Off or Auto, the calculator handles self-contained resistor questions locally without using a model slot. Always preserves an explicit web request. File and prior-turn references use the existing conversation path. Ambiguous values, inconsistent labels, unsupported circuit configurations and out-of-range inputs in recognized calculation requests receive clarification. Signed values, zero, AC impedances and resistor networks need a different solver.

Chat saves the calculator name and version with its answer. Lab keeps the input snapshot and a hash of the calculator and its registry for review and replay. The existing four Lab tools retain their previous source fingerprints so pending runs still verify.

## 2026-12-09 — Validate tensor and pipeline parallelism against the dense decoder

Use PyTorch tensor parallelism and GPipe with complete attention heads per tensor rank. Keep the residual stream replicated and combine gradients for tied embedding copies at the first and last stages. Begin with zero dropout and compare logits, gradients and optimizer updates on four CPU ranks before testing the combined layout with FSDP2 on a GPU cluster.

## 2026-12-09 — Require cited evidence for recognized measurements

For model-generated research drafts, verify recognized numeric values and units against the passages cited next to them. Treat common unit names and their symbols as equivalent. If a recognized measurement has no matching cited value, use the existing extractive answer path. This check covers measurement strings. Scientific interpretation, calculations and claims expressed in words still require independent evaluation.

## 2026-12-10 — Compare supported SI prefixes exactly

Normalize supported SI prefixes using exact decimal exponents before matching measurements to citations. This accepts equivalent notation such as 10 Ω and 0.010 kΩ while preserving the existing fallback for different physical values.

## 2026-12-10 — Focus public search on the last question in long research prompts

When public search is enabled, use a bounded final question or research request for prompts above the provider limit. Keep the complete prompt in the conversation, and check for private observations before calling a public provider. Use the same focused question for publication routing and evidence selection.

## 2026-12-10 — Preserve evidence for every named research subject

When a comparison names multiple instruments or specimens by identifier, reserve cited excerpts for every subject or abstain if the excerpt budget cannot cover them. In model drafts, require each quantitative statement to name one subject and check its measurements against cited evidence for that subject. Use the extractive fallback when a statement lacks that attribution or has several named subjects.

## Six-skill coding curriculum

The first coding pack uses original toy fixtures and the existing Data Factory promotion gates. The public smoke split covers all six skills. The demonstration trace records replayed commands and identifies its actor as a reference replay. Medha's future training traces require model-run provenance and independent isolated verification.

## Native coding pilot

The coding catalogue is read at a pinned revision for provenance. The local experiment uses freshly generated arithmetic fixtures and records code-generation tests on held-out operator–constant combinations. Prompt variants belong to the same split as their underlying task. Generated snippets are scored through a restricted AST evaluator. The pilot remains separate from the approved corpus and production model registry.

## 2026-12-11 — Audit the complete 1T layout without allocating weights

Check every decoder tensor shape and the full-context cache path on the meta device. Pass grouped keys and values directly to CUDA SDPA and omit the redundant mask on a single-token continuation. Preserve the architecture layout and the portable CPU attention path. Coding chat asks for a direct deliverable, a targeted verification command and an honest account of what ran. The shared prompt asks Medha to use the user's language and technical level.

## 2026-12-11 — Check Python replies and qualify grouped attention independently

Parse bounded, complete Python code fences in ordinary Code replies. Preserve the answer and include an advisory if a fence has a syntax error. Use the same grouped attention function in the model and a synthetic probe with the 1T head geometry. The probe reports its actual device and requires CUDA when requested.
