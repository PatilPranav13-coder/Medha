# Launch decisions

## Public workspace login attempts

Five consecutive failed passwords lock the account for one minute. Each subsequent failure after expiry doubles that delay up to one hour. Attempts during the lock leave its deadline unchanged. A successful login after expiry clears the count. The failure counts and deadlines survive process restarts. Existing sessions continue to work. Unknown addresses, incorrect passwords and locked accounts receive the same failure response. Per-IP rate limits also apply.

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

## Personal settings and subscriptions

- Medha already persists conversations per account. Search now covers entire saved message bodies and titles, and the JSON Lines export includes all of the signed-in user's saved conversations and messages. Account preferences enter inference at user-message priority.
- Personal chat contributions are opt-in and prospective. The private data pool holds a message reference and consent version. Its live review query excludes projects, assistant replies and withdrawn messages. Editing a contributed message withdraws it. Signing out does not change consent. This release stops at intake and review.
- An optional recurring Supporter subscription funds the workspace. Existing tools stay available on the free plan. Operators set currency, price, interval and renewal terms on their own Stripe account. The server reads current subscription status directly from Stripe, reuses open checkout sessions and sends customers to the hosted portal for changes. No live service is provisioned by installing Medha.

## Project library and plugins

- The authenticated project library combines the existing private originals, evidence reports and completed lab reports. Earlier text-only uploads keep their stored previews. Generated documents use the same original-file storage and are excluded from automatic evidence indexing and training intake.
- Project owners enable individual built-in plugins. Chart maker produces SVG directly from numeric coordinates. Document writer uses the configured Medha model. Image generator sends only the entered prompt and fixed rendering parameters to the operator-configured AUTOMATIC1111-compatible endpoint. The service must produce PNG. No external image service is provisioned when the app starts.
- Enabling a plugin grants the named action within one project. Disabling it preserves previously saved files. A plugin request ID prevents repeat submissions from saving the same output twice. Saved chat replies are independent snapshots.

## App Factory

App Factory reuses the model gateway, account budgets and existing candidate isolation. SQL-backed leases coordinate specialist waves across processes. Private revisioned file snapshots and exact path ownership support concurrent coding and reproducible source archives. The API, model coordinator and build worker have separate responsibilities. The default web build contract uses Python's standard library so isolated verification works without fetching packages. Native builders supply checked receipts and artifact bytes from separately provisioned platform hosts.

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

## App Factory plan correction and delivery

The coordinator may request one correction to malformed planner output for the same requirements revision. It stores validation feedback with the failed attempt and accounts for each model call independently. Dispatch of the corrected graph requires owner approval. A specialist that requests owner input waits for an explicit retry. Schema-constrained decoding is enabled per compatible model profile.

## 2026-12-11 — Validate Factory exports before verification

Planning and patch integration use the source export limits. A revision to shared requirements invalidates completed work that used the previous plan, even if the task descriptions stayed the same.

## Context for signed-in model calls

The app reserves reply space within the smaller of the configured model context and 8,192 tokens. Set `MEDHA_MODEL_CONTEXT_TOKENS` to the smallest served chat context when registering several models. Remote models default to 4,096 total and 512 output tokens. Without the server's tokenizer, budget one token per UTF-8 byte plus eight per message and 64 for the template. This conservative estimate can leave space unused, particularly for non-English text. Check the actual chat template and reported usage on the target model.

The complete current question and dated instructions are mandatory. Prefer complete passages for that question, followed by project details and memories, then fill remaining space with the newest complete exchanges. Read at most 128 history rows. If required text exceeds the budget, ordinary chat returns 422 before changing history. Research can still return cited excerpts when model synthesis cannot fit. Each draft citation must refer to evidence that reached the model.

The experimental native backend counts its own tokenizer's role markers and content exactly. When the normal instructions themselves exceed the available input window, it uses a short dated profile for ordinary dialogue and serves grounded requests from excerpts. Tiny checkpoints can still be too small for a particular question. The full conversation remains available in the workspace.

## Checking DC calculations in Engineering chat

Engineering chat and Lab use the same equations for one ideal ohmic resistor at steady DC. Enter two distinct positive quantities from voltage, current, resistance and power. Chat accepts prompts such as “What is the voltage across a 4.7 kΩ resistor carrying 2 mA?” and shows the substitution in SI units. The solver checks both V = IR and P = I²R to a relative tolerance of 1e-12 before displaying the result. This checks arithmetic under the stated assumption. Physical validation needs measurements.

Safety runs first. With web search set to Off or Auto, the calculator handles self-contained resistor questions locally without using a model slot. Always preserves an explicit web request. File and prior-turn references use the existing conversation path. Ambiguous values, inconsistent labels, unsupported circuit configurations and out-of-range inputs in recognized calculation requests receive clarification. Signed values, zero, AC impedances and resistor networks need a different solver.

The second chat parser accepts a requested base unit only when it matches the unknown. A resistor can see a stated voltage. For a resistive heater drawing current at a stated DC voltage, the answer describes resistance at that operating point only. Reversed unit roles, alternating current, extra qualifiers and other loads still need clarification. The Lab equations are unchanged. Recheck any pending resistor review against its recorded tool fingerprint before approving a run.

Chat saves the calculator name and version with its answer. Lab keeps the input snapshot and a hash of the calculator and its registry for review and replay. The existing four Lab tools retain their previous source fingerprints so pending runs still verify.

## Six-skill coding curriculum

The first coding pack uses original toy fixtures and the existing Data Factory promotion gates. The public smoke split covers all six skills. The demonstration trace records replayed commands and identifies its actor as a reference replay. Medha's future training traces require model-run provenance and independent isolated verification.

## Engineering execution foundation

Use the existing Factory verification phase as the job queue for a versioned web
build. Preserve the owner approval, SQL attempt fence and source ownership graph.
Keep package acquisition in the operator image build. Candidate containers receive
only reviewed tools and bounded snapshots. Resolve approved tools to immutable
image IDs, reject unsupported manifests, and verify compiled output in fresh
containers. Preserve failed evidence, separate source from distribution hashes
and require fresh checks after repairs. Leave the existing portable Python and
remote native contracts available. See [WP0 and acceptance gates](ENGINEERING_EXECUTION.md).

## Native coding pilot

The coding catalogue is read at a pinned revision for provenance. The local experiment uses freshly generated arithmetic fixtures and records code-generation tests on held-out operator–constant combinations. Prompt variants belong to the same split as their underlying task. Generated snippets are scored through a restricted AST evaluator. The pilot remains separate from the approved corpus and production model registry.

## App Factory and hierarchical memory integration

Join the two schema histories with an Alembic merge revision. Both published revisions retain their original ancestry so existing databases can upgrade from either branch. Only the combined head is accepted at production startup.

Apply the untrusted-record instructions whenever saved memories can enter the prompt, even when the turn has no citable evidence. The compact native profile omits saved memories with the other optional records to keep its shorter prompt within budget.

## Full-stack repair evidence

Bind automatic repairs to the original test contents and assignment boundaries.
An owner revision can deliberately change requirements. Preserve failed sources
and keep test output separate from trusted measurements. The CI browser may
open only a reviewed, hash-pinned example and contacts the offline server via
a temporary loopback bridge. Use the native checkpoint tokenizer before
attempting a live planner call. A successful preflight is only a capacity check.

## Native web planning experiment

Preserve the coding checkpoint and fine-tune a separate, versioned tagger on
original synthetic briefs. The model proposes features. Trusted code assigns
roles, dependencies, tests and file paths, then runs both Factory validators.
Use the planner only in an offline preview and isolated scheduler tests until
unfamiliar wording, omissions and negation have stronger evidence. Keep the
default coordinator, model gateway and owner approval unchanged. Publish
weights as expiring CI artifacts. See [model measurements and reproduction](WEB_PLANNER.md).

## ChromeDriver startup in acceptance tests

A GitHub runner refused the Factory browser connection about 1.5 seconds
after starting ChromeDriver. Check its read-only status endpoint before
each session using the shared 30-second wait. Require an explicit ready
response. Create the session once so retries cannot leave a second session
running or hide browser errors.


## App Developer execution

Keep the established factory API, project scopes, approval state machine, build history and worker queue. The user-facing name is App Developer. Preserve node_web@1 for the existing Python API with compiled TypeScript client. A distinct opt-in node_server@1 profile allows an actual TypeScript server and an isolated Chromium check without granting browser or compiler capabilities to the general agent tool registry. Backward-compatible auto selection remains the default.

Use migration 0021 for paused-run recovery and recent worker capabilities. Build evidence belongs to the owner of the corresponding immutable source attempt. A successful Node download contains source, tests, build scripts and exact dependency locks. Do not expose generated files through a live host preview. Keep the small local coding experiment separate from the planner until it can generate broader projects reliably.

## Native tokenization and supervision

Use versioned tokenizer state independently of dataset width. Widen new training streams to signed little-endian int32 while keeping int16 input and the legacy checkpoint vocabulary readable. Preserve the original training objective only on an explicitly resumed legacy run. Record document isolation in every new pretraining checkpoint. The starter chat trainer isolates transcripts and learns assistant output with target-aligned masks. Existing 1B and 1T configurations retain their original vocabulary and context pending controlled data and GPU measurements. See [native training](NATIVE_TRAINING.md) for exact commands, an SI-symbol experiment and limitations.

Use the same packed document boundaries across tensor, pipeline and data parallel training. Average summed losses over valid targets in each global update so a short document does not receive extra weight. Record the objective in the checkpoint. Reject incompatible distributed resumes and keep the older single-process resume behavior. See [distributed training](MEDHA_DISTRIBUTED_TRAINING.md) for the normalization and verification procedure.

## Native response streaming

Forward sampled token IDs to an incremental UTF-8 decoder for single-request chat. Preserve trimming, internal code indentation and the checkpoint hash in usage records. On cancellation, stop the producer even when the consumer closes between chunks. Hold back responses that require a full-answer check, including research citations and unified expert corrections. Generation still uses a single-model lock.

## Scientific catalogue consent and evidence

- Require an operator opt-in and a per-search choice for PubMed. In Papers it supplements the existing catalogues. In Research an explicit PubMed request selects that catalogue alone. The agent tool keeps its existing three GET destinations. No new service credentials, dependencies or database migrations are needed.
- Use local title ranking for PubMed requests. Keep work on a named topic separate from executing that work. Keep date precision, warnings and provenance when merging records, and retain the actual source of an abstract. See [scientific discovery](SCIENTIFIC_SEARCH.md) for operating limits and verification.

## INT-01 request routing

- Add explicit, signed-in task preview and confirmation. This keeps ordinary chat intact and prevents a pasted request from starting paid inference, a project build or Lab execution without confirmation. Public search is opt-in.
- Classify locally first with English rules and fixed capability and risk floors. Optional structured review may only add exact prompt excerpts. Inference never edits the execution contract. Use the existing project retrieval boundaries and treat retrieved text as data.
- Keep the existing chat model registry by default. Gateway routing is operator-controlled. Rank only authorized profiles with available budgets and authenticated benchmark evidence where present. Avoid invented scores. A changed selection requires a fresh preview.
- Store one private task row because a plan can be blocked, refused or cancelled before any execution record exists. Keep messages, run evidence, cancellation, approvals and charges in their current systems. Show unavailable environments honestly. See [INT-01](INTELLIGENCE.md) for the demonstration and limitations.

## INT-02 project continuity

- Derive recent project outcomes from the existing owner-scoped rows. This preserves deletion and approval boundaries and avoids copying private transcripts into a second index. Receipts keep references and selection metadata. Referenced content can later change or disappear.
- Resolve conflicting keyed memories before ranking. Project specificity takes precedence over global defaults and a newer value wins within a scope. Keep general notes and episodes independent. A correction invalidates old embeddings. Limit the claim to explicit keys and the bounded candidate set.
- Use deterministic extractive windows for long values. Keep evidence numbering separate from personalization and past work. A task receipt distinguishes local preview from selection. Model usage and verified results come from the existing ledgers and outcome records.
- App Developer can use reviewed project records in its initial planning request. It rechecks ownership, source integrity, expiry and available budget in the existing worker. Revisions continue through the existing repair workflow. No new dependencies, stores or execution permissions are required.
- Treat an explicit memory command as a local account or project operation after safety checks. Ignore web, contribution and tool settings for the command. Private text stays out of Intelligence classification, prior-task recall and chat replay. The owner's transcript and the live memory have separate deletion controls.
- Commit the memory in the same transaction as its acknowledgement and task receipt. A rejected receipt or changed project cancels that save. Regeneration cannot restore an older preference. Index only committed values when semantic memory is enabled and condition the update on the same record revision.

## INT-02 conversation history and scientific search

- Resolve the four overlapping chat and Intelligence paths together. Safety and private memory handling take precedence. An explicit PubMed request uses only its named catalogue. Check the full text and extracted topic for recognized private content before public searches, including agent paper lookups. Keep private observation questions on the project evidence path.
- Use [versioned extractive summaries](CONVERSATION_CONTEXT.md) in the same chat to avoid a second model call. Store a bounded selection of message identifiers and resolve it against the owner's live transcript. Keep saved memories separate. A disabled selection stays off across reloads and re-enabling starts a new window.
- Keep per-reply memory counts and summary usage independent of eligibility or discarded drafts. Project attachment receipts link only actual citations to verified passages. A changed citation cancels the save. An unavailable source cannot create a new reader link.
- Migration `0023_conversation_context` is additive and can run on SQLite and PostgreSQL. Rehearse it on a disposable restore before production. No new dependencies or model weights are required.

Keep the conversation controls and memory editor in the shared context panel on every screen size. On smaller devices, close the modal before focusing a citation in the transcript. Keep memory commands local, even when web sources were previously enabled. Only an explicit end event confirms a completed stream. After any terminal event or interruption, refresh the persisted transcript before enabling another send.

## Responsive web workspace

Use a shared Next.js interface for desktop, laptop, tablet and phone browsers. Keep both side panels visible from 1200 CSS pixels, move project context to a dialog below that width and switch navigation to a dialog below 900. The chat controls adapt to the space remaining after those panels are laid out. Native dialogs contain keyboard focus. The visual viewport and safe area insets keep the editor reachable without disabling zoom.

Treat Duo as a dual-screen device. Where the browser exposes viewport segments, keep the hinge clear and put the conversation and editor on separate screens when stacked. Use a single pane for forms and secondary tools. Browsers without segment information retain the ordinary responsive layout. No user-agent detection or additional packages are needed.

## Chat navigation and project files

A conversation keeps the project it was created in. Choosing a different project starts an empty chat and retains the unsent draft. A draft carried into a personal chat defaults to excluded from the data pool. Switching views cancels the previous message request. Scope the document list and upload feedback to their project.

Keep the existing file picker for an active project. When no project is selected, or a user drops a file on the conversation, show the file and destination before upload. Reuse the project and document APIs. A newly created project remains available if the upload fails. Dismissing upload feedback leaves the saved file in the library.

## Saved chats and code snippets

Use the existing conversation API for renaming and deletion. Both the title and the history menu open the same dialog. Require a separate confirmation for deletion and keep unsent drafts in the editor. Search the open transcript locally so a lookup never sends message text to another service. Match rendered text across syntax highlighting, with an outline around the matching message for browsers without custom highlights.

Wrap long lines per code block. Copy the original snippet independently of wrapping, Markdown fences and tool labels. If clipboard access fails, show selected text in a dialog for manual copying.

## Nivo product name

Use Nivo on the product, in assistant prompts and in new sample conversations. Accept both assistant prefixes on import. Issue a new signup notice version for the display-name change and leave recorded acceptances intact. Keep the repository URL, Python imports, storage keys, deployment variables, model identifiers, checkpoint formats and historical evidence compatible. Do not rewrite user content or replace text in generated answers.

## Native tokenization

Use v3 for fresh training and preserve the IDs and version stored in each checkpoint. Stream width is independent of tokenization. New corpora use 32-bit IDs, while legacy 16-bit input remains readable.

## Native draft integration

Combine the INT-02 evidence checks, the versioned trainer and the native training pipeline in a review checkout. Preserve role-based masks and the optional numeric copy loss. The alignment objective rotates the same positions with the decoder's shared cache. Bound the auxiliary matrix to 512 positions. Use an independent output file and fresh optimizer for a warm start. Hash and deserialize one open parent file and reject changes during loading. Keep experiments separate from the selected assistant.

Drain the native decode worker on cancellation before handing the generation slot back. Check the model file identity around loading and hashing so a replaced checkpoint cannot silently inherit a cached model's identity. Continue buffering grounded drafts until validation finishes.

## Saved memory controls

Keep private note contents collapsed until opened. Filter the personal and current project records locally before counting or searching them. Keep the edit form outside the responsive context drawer so a change of screen layout preserves the draft and its original scope. Show that scope when adding, editing or confirming deletion.

Use the effective sharing settings for the search indicator. A saved preference for web search must stay off while the user enters a memory command.

## INT-02 reply order and App Developer previews

Regeneration replaces the answer next to its original question. Keep the existing answer until the replacement, attachments and receipts can commit together. Preserve the order by timestamp and ID, use a new answer ID, and reconnect the saved summary pair. When tied timestamps leave no room for a replacement, return 409 and keep the transcript intact. A failed generation must leave the earlier answer available.

The first App Developer plan may use a previewed project fact only while its label and text still match. Document references must also match the original filename, page and unique passage at the reviewed position. Store fingerprints in the existing private task record and omit them from public receipts. Discard optional evidence that changed, disappeared or came from an older unbound preview. The user can preview again to include current evidence.

## INT-02 build evidence

Show a completed build as verified only when its recorded checks and platform builds passed and its source archive still matches the recorded SHA-256 digest. Apply the same test before using code in project history. A missing or changed archive leaves the original run intact and makes the task receipt report missing build evidence. No rebuild runs automatically.

## INT-02 research evidence

A project could exceed 5,000 passages through ordinary uploads. Rank the full authorized collection in batches of 128, keeping only query-term counts and the leading results. Compute BM25 statistics over the whole collection so the rank is independent of batch boundaries. Hybrid search retains up to 64 candidates from each ranking. The extra scans trade latency for predictable application memory. Search time still grows with project size. No new index, embedding provider or background upload is required.

Only request a query vector with semantic search enabled and a matching stored vector. Release the connection while waiting. If the eligible text changes, discard the semantic result and use current keyword matches. Run the scan off the event loop and finish using the session before returning it on cancellation. Recheck authorization and passage identity on lookup. Ambiguous, stale and missing positions cannot silently select a replacement.

New research answers carry quote offsets and digests. Check a generated draft before saving or streaming it. Prefer complete source sentences when a proposed paraphrase cannot be verified. A short reading requires the same subject, quantity, value and unit in a single affirmative measurement. Reject a paper title that shares only one word with a topic of three or more significant terms. This can miss relevant paraphrases. Catalogue results identify publications and cannot substantiate claims about their findings.

Recheck the saved answer, quote coordinates and source snapshot together for task and attachment receipts. Earlier number-only citations remain readable with their original checks. Digests detect changes and provide no authentication against a writer who can change both data and digests. Ordinary coding answers using a project file outside research or web search retain their original citation behavior.

## Numeric supervision

Use an optional training-only alignment loss for copying decimal tokens in authored numeric tasks. Compare it with an equal-length continuation of the same checkpoint without alignment. Evaluate by exact generation, include separate wording probes, and retain the earlier scores as development evidence. Do not promote the pilot to production.

## Unicode BPE and local training corpora

The initial v2 pilot used v2 as its default. Version 2 already shipped with another splitting pattern, so tag new states with `splitter: unicode`. Preserve both v1 and untagged v2 states as written. Keep historical coding pilot recipes on v1. Update all readers before using newly fitted models.

Track live occurrences of adjacent pairs to avoid rescanning even the unaffected parts of a changed word. The index trades higher peak memory for faster fitting. Use explicit local files, integer frequency weights and separate held-out files. Record a digest of the ordered training inputs and weights independently of evaluation data. See the [tokenizer measurements](NIVO_TOKENIZER_EVAL.md).

## Compact pair indexes and corpus balance

Keep merge ranking, checkpoints and inference unchanged. Use packed arrays for links and occurrence positions. Validate obsolete edges when selecting a pair. Once a merge changes an edge, the new token ID exceeds all previous IDs, so the old pair cannot return at that position. Only pairs with identical components require overlap ordering. Keep frequency counts as Python integers.

Apply the optional `ja-zh-code` preset to labeled training files only. Explicit weights take priority. The default remains uniform because better Japanese and Chinese compression can cost tokens in other scripts. Separate evaluation-only groups allow comparisons on the same held-out data even if training domains differ. See the [measurements and trade-offs](NIVO_TOKENIZER_DOMAINS.md).

## Multilingual v2 encoding

Keep existing v1 and v2 behavior on load. Introduce `multilingual-v2` as an opt-in profile for new fits. It combines training weights with a minimum-token path through each bounded piece. Its `unicode-shortest` state tag makes incompatible readers reject the vocabulary. The BPE trainer still produces identical merges for identical piece counts. Index ordinary tokens by their byte strings and candidate lengths by four-byte prefix, keeping role IDs outside the index.

Use the [comparison gate](NIVO_MULTILINGUAL_V2.md) to check each target language independently. A lower total can conceal regressions. Keep the new profile optional because it costs some extra tokens on other groups at 32k and 64k.

## Tokenizer v3 and checkpoint replay

Use a dedicated version for Unicode word boundaries, grouped code punctuation and minimum-token encoding. New fits default to v3 after the [paired comparison](NIVO_TOKENIZER_V3.md) reduced pooled counts and mean per-language cost at all three sizes. The old version numbers keep the original untagged splits. Tagged v2 models keep their saved encoder. An unspecified version on a supervised warm start inherits the source state. Never reuse embedding rows under different token IDs.

Keep the equal-character training recipe separate from two higher Japanese and Chinese weighting options. The latter protect Han-script coverage at a cost in other domains. Use a fresh, bounded CPU chat pilot to verify the measured vocabulary end to end. Keep the original models and production settings untouched.

## V3 coding and engineering continuation

Keep the existing pilot vocabulary and all previous training/test partitions. Hold out complete operations with constants and ordered equation values before writing variants. Check Python answers against a small arithmetic interpreter without executing generated programs. Separate exact code, equation substitution, unseen wording and handwritten scenarios in the [training report](NIVO_TRANSFER.md). Treat the scores as development diagnostics because they informed the second pass.

Use the optional supervised projection in the small chat trainer. Keep all tokens in attention, then select only scored positions before final normalization and the vocabulary layer. Compare both gradients and loss with the original full projection. Ordinary inference, cache use and the checkpoint layout stay unchanged.

## Workspace prompt in the native pilot

The decoder saw a dated system instruction in signed-in chat that the original pilot never saw during training. Keep that application instruction and the original control recipe. Permit a matched comparison with the same questions and a rotated date in the training prefix. Reserve the evaluation date and keep the entire prefix out of the supervised targets. Check both generated replies and saved messages before drawing conclusions about the workspace.

Give paired runs an independent, opt-in batch seed. Dropout previously changed which rows a run saw when prompt lengths changed. Preserve old experiments by default and store an ordered row-index digest for paired runs. Apply this protocol to the v3 transfer harness as well as the v2 pilot.

## Native post-training and checked research answers

Use the native decoder, its own tokenizer and a frozen copy of the same checkpoint for preference comparisons. Supervised training uses the existing role mask. Pairwise and online updates score only the final response. A verifier can compare observed values, units, source numbers and missing or conflicting evidence without executing a generated command. Unknown reward types fail closed.

Train and compare experiment candidates in fresh local directories. Keep weights, input records and individual outputs outside Git. A validation or test run must never select a live chat model automatically. See [post-training](NATIVE_POSTTRAINING.md) and the [preference review guide](MEDHA_CONSTITUTION.md).

## Source supervision for measured answers

Keep the study in the native training branch. Use extra attention and token losses only on reviewed training rows. The regular decoder receives just the question at evaluation time. A matching citation or a correct unit alone cannot pass a numerical answer. Record a change in observations separately from a change in specimen names. The latter exposed a transfer failure in every candidate. See the [matched comparison](NATIVE_POSTTRAINING.md#learning-which-row-supports-an-answer).

## Training variation and transfer

Use the same initial checkpoint, targets, tokenizer and sampled records for both arms. Vary the names and prompt lengths only in training for the second arm. Reserve separate transfer labels. Publish each test condition independently so improvements on unfamiliar wording cannot hide losses in numerical accuracy. See the [variation study](NATIVE_POSTTRAINING.md#how-much-does-the-wording-matter).

## Measure the native checkpoint behind chat

Use the canonical native loader for `--brain medha` in the capability and timing commands. The previous experimental adapter could measure a different checkpoint under the requested model label. Bind the run to the loaded bytes, verify every completed turn and count checked replies separately from decoder work. Keep the served release gate distinct because local inference bypasses admission, storage, retrieval and transport. Exclude incomplete and mismatched runs from model comparisons. Keep review text in the private spreadsheet only.

See the [native measurements](NATIVE_CHECKPOINT_EVAL.md) and [reproduction procedure](CAPACITY.md#check-a-local-medha-file).

## Requested physical quantity

A learned formula must pass the arithmetic verifier before the native planner can approve it. Require compatible physical dimensions when the user explicitly names a supported quantity. Keep operand scale checks independent. A mismatch causes abstention, with no substitution of an unverified formula. See the [signed-in regression](NATIVE_QUANTITY_CHECKS.md).

## Evidence for permitting a calculation

Keep the [paired scientific classifier](PAIRED_SCIENCE_EVALUATION.md) offline. Count a matched pair as successful only when the complete question is solved and the incomplete twin is declined. The candidate passed more pairs but gave more unsupported answers than the installed system. Do not replace the installed checkpoint or change the default planner.

## Evidence for capability checks

Grade instruction prompts against the constraints they actually state. Verify HTML structure and CSS declarations in bounded offline helpers. A native multi-turn response that lost earlier turns cannot demonstrate retention even if its last string matches. Include the markup helper in the benchmark digest. Regenerate comparisons under the same code and generation policy. Never pool historical and updated scores.

An intentionally constant checkpoint must fail all six categories after answering every turn with both isolated code workers available. Test the report, counts and reason for failure so an infrastructure fault cannot masquerade as a successful negative control.

## Checkpoint identity during post-training

Retain the same sampler for the signed-in decoder and capability receipts. Reuse the native trainer's single-file hash and load check before evaluating a parent or creating a candidate directory. Compare the loaded digest with the inputs read at preflight and recheck all three inputs before publishing. A change invalidates the run. Include the verified digests, method, seed, tokenizer version and update count in the candidate so that its lineage is still available if the metrics file is separated.

## Controlled pretraining and the numeric continuation

Keep two different starting points. The previous v3 pilot measures changes in assistant behavior. The 256-token, 96-wide CPU pretraining experiment measures general-text retention during chat fine-tuning. Both use 8,192 entries but their paired vocabularies are different. Replay checks the full tokenizer state before sampling from the training stream. Use a separate random generator so that replay cannot change the chat batches.

Group paper revisions, source modules and translations of one source key before hashing to partitions. Exclude test rows from BPE, pretraining and model selection. Keep separate numerical validation values and original evaluation questions. Preserve intentional replay weights in earlier experiments by making chat deduplication an option and enabling it in the new recipe. Reject overlapping supervised chat contexts when validation is supplied.

Keep the bundled chat file as an installation check. Limit default exposure to 25 updates of four examples each. Report an explicit size error for messages outside the checkpoint context instead of dropping earlier instructions. Only fresh chat models get the larger default context. See [training and evaluation](NIVO_NUMBERS.md) for evidence and remaining limitations.

Use a checkpoint-specific v3 ASCII digit profile for the follow-up continuation. Persist it explicitly so that chat, evaluation and future warm starts agree. The vocabulary IDs, merge table and all untagged tokenizers keep their original behavior. Test the final model on a separate set of questions written after training stopped.

## Instruction following and rephrasing

Use the previous decimal checkpoint as a fixed parent. Continue with authored multilingual questions, programming variants and multi-turn corrections. No external downloads, user transcripts, tools or answer rewriting are part of this training data. Keep the vocabulary and inference path unchanged. Reserve full prompts, new instruction templates and ten two-digit values for evaluation. Keep four other values for validation.

Report both fixed-history and generated-history results. In the latter, only the model's actual replies can become context. Missing end tokens and overlong conversations count as failures. For number updates, test both presentation orders to expose a last-number shortcut. See [the pilot report](NIVO_INSTRUCTIONS.md) for test boundaries and results.

Keep the first instruction checkpoint as a comparison point. Its failures on updated values motivated an extra short pass with alternate correction wording, both orders of old and new information, and preference changes. Retain a deterministic sample of earlier examples and evaluate both checkpoints on identical cases. Use a separate late wording check after the last update because the earlier checks informed that change.

## Nivo list operations, equation substitution and multilingual conversations

Continue from the refined instruction checkpoint. Train each list operation with both comparison signs and pair both orders of measurements with the same engineering expression. Add localized name changes and short lessons in the eight existing languages. Keep the parent tokenizer, architecture and inference code fixed. Use locally authored examples and deterministic rehearsal from both earlier recipes.

The earlier 40 failures motivated this training. Keep those cases and the earlier 66 conversations frozen by digest. Check additional wording, input order, unfamiliar names and topic-dependent follow-ups separately. Replay generated answers, require EOS and report complete conversations as well as final replies. Compare list syntax trees without running generated code. Keep the experiment separate from app defaults. See [results and limits](NIVO_TRANSFER_RESULTS.md).

In long supervised chats, only the last response ends in an explicit EOS training target. Add a second recipe with a separate complete example for every prefix ending in an assistant response. Deduplicate shared prefixes, reject conflicting intermediate targets and keep the same validation corpus. This preserves the normal chat encoding and teaches response boundaries without inserting end tokens inside ongoing conversations.

## Nivo 100-layer CPU experiment

Count hidden layers as full decoder blocks. Keep width 96, tokenizer v3, and the checkpoint loader for existing models. Insert 97 distinct residual blocks immediately before the last trained block. Start their output projections at zero to verify exact preservation before optimization. Train the inserted blocks, then adjust the last two with a cached, frozen prefix. Measure residual activity and remove each layer individually to check for an effect on next-token scores.

Train a separate, optional copy distribution on synthetic user turns. Limit the source to the previous two user messages in a role-tagged conversation. Reject malformed role sequences and avoid sourcing text from tools or system messages. A learned abstention option and confidence threshold reduce accidental copies. Keep generation and reference-history metrics separate, including tests introduced after training. Distribute the CPU weights as an unpublished draft alongside the measurements. Leave deployment and larger-model presets unchanged. See [results and limitations](NIVO_100_LAYERS.md).

## Nivaru product name

Rename the current user-facing product, assistant prompts, display labels and new sample conversations to Nivaru. Retain historical Nivo and Medha corpus prefixes, exact experimental fixtures, published results, model and checkpoint identifiers, repository URL, settings, storage keys and import paths. Version the renamed signup notices without modifying prior consent records. Do not rewrite historical or user-authored replies. The rename does not train or replace any model weights.

## INT-02 native validation and checkpoint identity

A workspace transcript can start with a system instruction and can interleave tool calls and tool results. Match the actual supervised assistant and tool-call positions used by the tokenizer. Keep the system message in training deduplication because it conditions the reply. Ignore that initial wrapper when checking split isolation so changing the date cannot move a seen question into validation. Distinct user questions under a common system message remain eligible. Treat `tool` and `tool_result` as one context role because the decoder encodes them identically.

Hash and load the same open checkpoint in the transfer, numeric and language evaluators. A change detected while loading aborts the measurement. A later file replacement must leave the whole instruction audit on its original in-memory model, including dialogue with generated history. Check the language corpus digest on both sides of scoring. These checks bind local evidence to its inputs. They cannot establish the trustworthiness of a downloaded model.

A failed SQL or markup checker must leave a task unscored and block the release gate. Invalid submissions still receive a negative verdict when the worker completes normally. Keep the draft engine's word pointer in the native benchmark fingerprint so results cannot be compared across silent changes to decoding.

## Numeric supervision in multi-turn chat

When the tokenizer separates digits, a single token can refer to different measurements or a different place within one measurement. Train the auxiliary attention head only on identical contiguous sequences of decimal tokens at the same offset, within the current user turn. Preserve every occurrence of a repeated number. Intervening tool results remain excluded, and generated values without a matching run keep the ordinary language loss alone. This check covers token runs, so punctuation separates the components of a fraction or decimal. It does not verify arithmetic or change decoding. Existing checkpoints must be evaluated separately from further training.

## What a checked scientific reply means

Treat the requested quantity and output unit as independent constraints on a native proposal. Reuse a common unit grammar for measurements and requests, preserve case and scale, and decline unsupported compound units instead of accepting a shorter prefix. A successful check covers arithmetic and recognized units only. Keep the model responsible for the proposed operation. Record declined results and separate calculator replies independently in the [signed-in regression](NATIVE_QUANTITY_CHECKS.md#requested-dimensions-and-scales-in-signed-in-chat).

## Nivaru local scripts, instruction following and CPU generation

Train the final two decoder blocks and select the update fraction by token-weighted validation loss. Use current starter text by default. An explicit replay flag reconstructs the pre-rename assistant responses in memory for historical checkpoint reproduction. Keep the original training fixture and application settings on the main branch intact.

Train separate selectors for single-turn fields and prior user spans. Require enough confidence to copy, retain abstention, and exclude system and tool content. The float32 CPU path reuses rotary factors and request-local copy plans. All 100 layers run. Compare speed and exact output against the original path and keep a fallback for other precisions, older PyTorch releases and prefix sharing.

Keep the experimental weights in an unpublished GitHub draft. See [the training and evaluation report](NIVARU_LOCAL_RECALL.md) for selection, known failures and reproduction.

Keep the positional CPU generation option from the main branch and accept streaming callbacks by keyword. Both paths publish sampled token IDs through the same generation loop. Prefix sharing still uses reference decoding.

Native benchmark identities also include the CPU decoder and both learned pointer implementations. A change to how the checkpoint generates tokens requires a fresh measurement.
