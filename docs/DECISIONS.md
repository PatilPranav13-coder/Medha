# Launch decisions

## 2026-11-30 — Connect a bounded paper reproduction workflow

- Serialize the existing agent-run quota and all Studio quota writers on the
  same owner row used by reproduction publication. Two-session tests cover
  commit/rollback at the last run slot and concurrent template/publication at
  the last Studio slot. Preserve optimistic file revision guards.
- Preserve historical call profile IDs and explicitly label provider/model names
  as profile configuration at publication. The existing ledger lacks a frozen
  name snapshot; do not infer one or expose private provider continuation data.

- Build `feat/paper-reproduction` on the already tested `feat/agent-harness`
  dependency (`d25eaf4`); latest main is still `7c670fd`. Preserve the seven
  harness commits and publish the combined feature without rewriting history.
- Reuse agent and Artifact records instead of a second workflow queue or new
  tables. Create source snapshots and a queued run atomically.
- Start with CSV descriptive statistics and ordinary least squares, existing
  reviewed computations and standard-library sandbox images. Broader scientific
  methods and dependencies require their own validated integrations.
- Protect mandatory source, numeric, citation and executable criteria even on
  generic approval routes. Resolve dataset references server-side so uploaded
  CSV cannot enter the model context as trusted criterion instructions.
- Use fixed independent tests and immutable source receipts for publication.
  Report a numeric target match separately from scientific reproduction.
- Provide a trusted numeric viewer and revision-bound Studio source import.
  Generated web code is not executed inside the main application origin.
- User authorization covers building and publishing these changes to GitHub.
  No provider, credential, paid service or production host is selected silently.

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

## Agent harness implementation

- Follow the requested database-backed queue rather than the README's aspirational Redis direction. The existing computational executor is synchronous and supplies approval/CAS patterns, not a queue to reuse.
- Keep the old model catalogue and native verification contracts. Add opt-in gateway metadata without changing existing chat behavior while the agent feature is off.
- Treat task completion and verification as distinct states of evidence. Passing checks bind to exact artifact/criteria hashes and establish only their documented boundary.
- Do not promise exactly-once external effects from a completion row: use idempotency and reconciliation, and stop uncertain non-idempotent retries for review.
- Preserve conservative usage reservations when a provider's final usage is unavailable. This may overestimate costs but cannot silently grant a free retry.
- Preserve root websearch protections and document its separate DNS validation/connection resolution race. Do not expose arbitrary agent URL fetching until that boundary has a verified solution.
- Develop the native models, browser/computer use, richer file formats and domain solver integrations separately; the current work packages establish the harness they can later use.
- Commit a terminal report and its last completed step in the same transaction; a recovered worker must not reinterpret a completed verification as an invalid phase.
- Pause uncertain non-idempotent effects on ordinary execution exceptions as well as process crashes. Response loss is not proof that an external effect did not occur.
- Replay uses a pure reducer over recorded model/tool outputs and verifies their hashes. It does not issue fresh effects or convert historical evidence into new verification.
- Use a capped tmpfs plus fixed bounded file-transfer helpers instead of mounting a host workspace into candidate containers. A post-execution host-directory quota alone cannot bound live disk consumption.
- Publish immutable workspace snapshots through a fenced database pointer. This keeps crash recovery from exposing half of a multi-file result; collect superseded snapshots under the run lock.
- Give each sandbox attempt a distinct container identity and a PID1 lifetime fuse. Stale cancellation must not kill a replacement attempt, and a crashed worker must not leave an indefinite sleeping container.
- Treat owner-authored project instructions as task settings; document passages, memories, workspace notes and model summaries remain untrusted data. Automatic context retrieval uses local BM25; semantic retrieval requires explicit opt-in.
- Reserve the conservative UTF-8 estimate even when a supplied tokenizer returns a smaller number. Preserve complete tool-call/reply groups and opaque provider continuations; never clip function arguments to fit a prompt.
- Store preview sources by sanitized content hash within the owner/run, with explicit object/count/total quotas. On quota exhaustion, preserve partial work and stop rather than silently discard audit history.
- Record cheap-tier compaction as a normal budgeted model step. Reject summaries that lose source IDs or required constraints; retain the raw transcript and treat accepted summaries as untrusted state. Keep JSON checkpoint copies detached until mutations are complete so intermediate database autoflush cannot lose a phase transition.
- Prompt-cache hints are opt-in and provider-specific. Anthropic five-minute caching reserves the worst-case 1.25x input write price and assumes no discount; live cache effectiveness remains unmeasured.
- Tool grants are operator-controlled per owner and intersect the run's explicit selections. Absent owner policy grants only the eight fixed local read/computation tools; an explicit empty policy revokes them. No HTTP self-grant endpoint is added.
- Bind exact approvals to tool schemas/version/security metadata and the effective owner/run policy. Recheck the current lease, active step and grants before dispatch; a changed policy cannot inherit an old approval.
- Preserve handler receipts in started steps during recovery. Memory creation and its receipt commit together, so a response-loss retry does not duplicate a note or recreate one deleted by its owner.
- Keep optional generic web search/fetch unavailable while the root websearch DNS-validation/connection race remains. Fixed scholarly metadata providers use the existing normalization with bounded transports and network approval.
- Defer the P1 MCP transport behind the reviewed ToolSpec adapter seam. The current official protocol was read; no untested remote client, ambient credential forwarding or stdio process launch is exposed.
- Bind verifier records to the exact approved criteria, candidate, workspace, proof step and repair round. Revalidate those records for public verified reports and replay; a stored display label cannot replace intact evidence.
- Aggregate a current failed check as failed even when another required check is stale or missing. Only a complete current passing set can be verified, and a model-review-only set remains unverified.
- Run executable verification through the ordinary tool registry and sandbox queue, including exact approvals after taint. Use fixed image helpers and worker-bound structured measurements; candidate-printed success text is never a test count. A test that changes its subject fails.
- Scan the complete bounded workspace inventory for code review, including files omitted from the proposed paths. Preserve the existing approved Ruff dependency and correctness rules; Node syntax checking alone cannot satisfy full lint.
- Check the actual successful provider/model identity after fallback before accepting an independent review. If the full candidate and evidence cannot fit, return inconclusive instead of reviewing an omitted candidate. Model review is advisory evidence, not proof.
- Recompute supported numeric references independently with explicit units and bounded tolerances. Citation checks establish owned source identity and verbatim spans; they do not establish scientific support for every surrounding claim.
- Evaluate the harness through the actual gateway, worker, registry, queue and verifiers with finite provider scripts and exact artifact-hash sandbox fixtures. Fake success is a tested infrastructure boundary, never a model-quality or container-isolation score.
- Keep real evaluation data in isolated fixture databases while routing live inference through the canonical consenting owner's gateway and ledger. Add serialized suite caps without creating fresh daily allowances, and preserve unknown/reserved usage in the report.
- Require exact reviewed plan/action approval in the real evaluation driver. Fixed hidden tests are kept out of model context, but their presence inside a container is not a claim of protection against hostile runtime tampering. Unsupported fault injections remain pending.
- Provide a bounded no-op safety-hook interface for goals and validated actions. Policy denial occurs before effects; exceptions and late/invalid decisions fail closed. This does not replace the existing classifier or add a streaming-output safety claim.
- Distinguish ordinary worker completion from actual claim interruption when the task and watcher finish together. A normal plan completion must not request cancellation; a lost lease still cleans up its exact claim. Keep deterministic regressions for both outcomes rather than weakening the cancellation assertion.
