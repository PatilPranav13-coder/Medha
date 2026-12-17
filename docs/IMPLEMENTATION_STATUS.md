# Medha implementation and remaining work

This matrix reconciles the README and the supplied master development checklist with the unified implementation. “Implemented” means software exists with tests for its stated boundary. It never means trained intelligence, domain certification, physical execution or production operations have been demonstrated.

## Branch consolidation

The consolidation preserves `main`'s data factory and rights-aware acquisition kits, `integration/medha-research-stability`'s native model/evaluation work (PR #6), and `medha-2.0`'s Next.js/FastAPI research workspace (including PR #4). The canonical application is `backend/app` plus `frontend/src`. Its database follows Alembic; the independent old launch application and SQL migrations are historical. Do not point the new app at an old launch database.

## Master-checklist status

The [v1 integration map](V1_INTEGRATION.md) traces each of the 15 release requirements to the running app, the remaining changes and the evidence needed for acceptance.

| Checklist phase | Implemented scope | Remaining acceptance gates |
|---|---|---|
| 0 — Foundation | Consolidated application/model/data/evaluation code; pinned Python dependencies; frontend lockfile; local initialization; Docker configuration; backend/frontend/migration/evaluation CI | Branch protection and release policy; separately operated dev/staging/production; deliberate legacy data migration |
| 1 — Core platform | Public Free accounts with versioned signup consent, invitation-only lab and enterprise membership, profiles and subscriptions, opt-in data contributions, private project libraries and plugins, revocable sessions, model selection and usage records | Shared workspace content and billing, account recovery, object storage, distributed ingress limits and storage quotas, operational backups and monitoring |
| 2 — Research Lab | Crossref/optional OpenAlex/Semantic Scholar metadata; bibliographic collections and RIS; saved searches; PDF/text parsing; page-aware passages; retained authenticated originals; source/rights metadata and SHA-256; BM25 + compatible embeddings with reciprocal-rank fusion; extractive comparison/reports with source snapshots and explicit no-evidence abstention | Licensed full-text acquisition, OCR/layout/equation/table extraction, author graphs, learned reranking, contradiction/scientific synthesis evaluation, human-reviewed literature quality benchmark |
| 3 — Research agent | Approved deterministic workflows plus an opt-in model-driven plan/act/observe/verify loop; owner-scoped background claims/checkpoints; exact tool approval; budgets, context, repair, cancellation/recovery and replay | Measured autonomous research quality, dynamic dependency scheduling, scientifically evaluated hypotheses, expert-reviewed research-quality benchmark |
| 4 — Computational Lab | CSV descriptive statistics/approximate uncertainty; least-squares regression; ideal Brayton parameter sweep; RK4 exponential decay versus analytic reference; finite/range/resource bounds; tool/version/source hash; exact input/result snapshots and exports; separate container-isolated Python/JS candidate evaluation | Notebook UI and approved NumPy/SciPy/Pandas/Jupyter image integration, optimization/Monte Carlo, validated OpenFOAM/SU2/OpenMDAO/FEA/QuTiP connectors |
| 5 — Engineering Lab | Ideal Brayton efficiency calculation with ideal-gas assumptions and units; analytical/numerical reference checks for supported tools | Validated aircraft sizing/aerodynamics/structures; real engine cycle/component/thrust models; semiconductor/RTL/EDA; materials database; quantum, robotics and other specialist workflows; independent expert review |
| 6 — Studio | Experiment-tracker template and App Factory with approved requirements, parallel specialist tasks, durable state, private source downloads and isolated web builds | Additional dependency toolchains, Git/deploy integrations, provisioned native platform workers and measured live application-generation quality |
| 7 — Model Lab | Native Transformer and byte BPE; GQA/RoPE/RMSNorm/SwiGLU; GQA-aware SDPA; static preallocated per-request KV cache for default-precision decoding; bounded 4-entry/64 MiB system-prefix KV LRU; optional FP16/BF16 retained-cache mode; repeatable KV latency/memory benchmark harness; rights-aware preparation; held-out overlap protection; tiny deterministic training/resume tests; safe checkpoints; corrected top-p sampling; 1B training architecture; 1T parameter/topology estimates; optional native serving adapter | Paged multi-request KV allocator; cache eviction/offload; speculative decoding; MLA/Mamba/Titans/MoE experiments; approved useful corpus; actual CUDA 1B smoke run/throughput/memory/recovery; meaningful 1B pretraining/SFT/evaluations; model experiment dashboard/cards; FSDP/tensor/pipeline parallelism; any measured 1T training |
| 8 — Knowledge/memory | Project documents, exact retained originals, source URLs/rights labels, page passages, embeddings tagged by model, file/passage/result hashes; typed/importance-ranked/expiring memories; explicit 'remember' capture; deterministic same-key consolidation; optional opt-in semantic memory vectors and hybrid retrieval; bounded project-scoped retrieval and separate memory token budget | General background transcript mining, LLM-driven fact extraction, robust contradiction/temporal resolution, learned reranking, global versioned source registry, concept/knowledge graph, source revision conflict detection, full scientific-document parsing |
| 9 — Infrastructure | Local non-root Docker services, persistent volumes, database migrations, live/ready health endpoints, cookie/origin protections and CI | Hosted service, managed PostgreSQL/S3, GPU inference service, TLS/secret operations, tested backup restoration, distributed limits, load testing, regions/data residency, incident response drill and independent security assessment |
| 10 — R&D pilots | Testable synthetic workflows and reviewable artifacts for a narrow research loop | Real expert-reviewed literature/research projects, aircraft/chip/materials/quantum demonstrations, external research teams, measured benefits, reliable institutional onboarding |

## What works without a model

1. Create an account and private project.
2. Upload a text/PDF/CSV source and preserve its original bytes, hash and page references.
3. Search/compare evidence; create a stored extractive report or abstain if no evidence matches.
4. Enter a hypothesis/protocol and select a registered computation.
5. Review the exact inputs and assumptions, approve, execute, inspect numerical checks, replay and compare.
6. Export the evidence report and experiment record for independent review.
7. Generate/edit/export the fixed experiment-tracker application template.

Semantic embeddings are optional and their provider is contacted only on explicit opt-in. Evidence extraction and computation are useful deterministic operations; no system claims to autonomously understand or verify a scientific theory merely because these functions run.

## Evidence and boundaries

- Every source-linked report uses actual stored passages. It labels excerpts as evidence for review, not proof of the requested claim. No-match reports state that evidence is insufficient.
- Every computational run freezes inputs and tool identity before approval. Completion records a computed or simulated result; physical verification is never assigned by these tools.
- The [native coding pilot](MEDHA_CODING_PILOT.md) measured learning on one Python arithmetic task family. The varied-prompt checkpoint passed 6/6 standard prompts and 1/6 on a longer paraphrase. Coding-model acceptance and production promotion remain pending.
- A tiny random-initialized checkpoint verifies inference/training mechanics. It does not establish 1B model quality, research ability, coding competitiveness or scientific expertise.
- Model API tests use fixtures except the tiny native checkpoint round trip. No external inference credential, GPU training job, paid service, solver license, real laboratory or public deployment is assumed.
- Docker-dependent execution and PostgreSQL checks are separate CI gates. Local environments lacking those services must report skips rather than claim a successful container/production demonstration.

## Next work in dependency order

### Agent harness branch

WP1 is implemented behind default-off flags: normalized Chat Completions,
Responses and Anthropic adapters, operator model profiles, owner allowances,
fallback/circuit breaking, conservative atomic run/user/global budgets and a
usage ledger. Existing model catalogue and native verification contracts remain.
168 offline gateway tests pass; the full WP1 gate has 410 Python tests plus four
frontend tests passing and six explicit Docker skips. Provider contracts were
checked against official documentation; no live provider or real-model quality
evaluation was performed. PostgreSQL execution remains a separate CI/owner gate.
See `MODEL_GATEWAY.md`, `PROVIDER_CONTRACTS.md` and `AGENT_ARCHITECTURE.md`.
WP2 adds durable agent runs/steps/events, database claims and fencing, a separate
worker, exact plan/tool approvals, pause/cancel/recovery, recorded-output replay,
authenticated rate-limited SSE and a run console. 95 agent tests and 20 new frontend
tests cover the stated boundary. The full WP2 gate is 505 Python plus 24 frontend
tests passing, with six Docker skips. Completion remains explicitly unverified
until WP6 supplies applicable passing records. No execution tool is enabled by the
WP2 default runtime.

WP3 adds the separate sandbox queue/worker, six workspace/execution tools,
immutable workspace publication, fixed Python/Node image builds and a Docker-only
runner. 153 new offline sandbox tests pass. Eight real-container gates are present
but **PENDING OWNER RUN** because Docker is absent here; CI builds the images and
requires those tests to execute. The web and agent services receive no Docker
socket. The runtime supports UTF-8 text artifacts and standard libraries; binary
artifacts and third-party scientific packages remain future integrations. The
complete WP3 gate is 658 Python plus 24 frontend passes, with 22 skipped executions
covering 14 distinct Docker cases.

WP4 adds conservative context assembly, atomic protocol groups, escaped untrusted
content, sticky taint, owner-scoped content hashes and retrieval, a queued NOTES.md
scratchpad, and recorded cheap-tier compaction. Its 1,000 randomized assemblies
fit their budgets. Summaries must retain source IDs and required constraints; raw
steps remain stored. Prompt-cache hints are optional and conservatively priced.
The full WP4 gate and its exact counts are recorded in `VALIDATION.md`. Actual
summary quality, provider caching and PostgreSQL execution remain owner gates.
See `AGENT_CONTEXT.md`.

WP5 supplies a validated registry with 16 built-in tools, operator-controlled owner
grants, explicit run allowlists, policy-bound approvals, metadata-only audits,
timeouts, input/result schemas and durable memory-write receipts. The console
supports selecting permitted tools and explicit execution/network preapproval.
Local project/evidence/memory reads, existing deterministic computations, bounded
fixed-provider paper discovery, content fetch and the six sandbox tools share
this boundary. The full gate is recorded in `VALIDATION.md`. Optional MCP transport,
generic web search/fetch and metered semantic agent retrieval are deferred as
described in `AGENT_TOOLS.md`; no remote-tool compatibility is claimed.

WP6 integrates six acceptance-check types, immutable version-bound proof records,
bounded repair, and final reports that retain failed and inconclusive evidence.
Numeric references use independent calculations; citations resolve owned stored
passages and exact spans; schema checks validate bounded strict JSON. Executable
checks use ordinary approvals and the sandbox queue with fixed structured test
helpers. Code review scans the bounded complete workspace and uses approved Ruff;
Node syntax checks remain inconclusive for full lint. Independent-model review
checks the actual provider identity after fallback and cannot verify a run alone.
Public reports and replay recheck proof integrity. See `AGENT_VERIFICATION.md`
and the actual local gate in `VALIDATION.md`. Hostile-code attestation, live review
quality and real Docker execution are not established by the fixture tests.

WP7 adds a 26-task scripted corpus exercising the real gateway ledger, worker,
registry, queue and verifiers. Its offline evaluation has 26 expected-outcome
passes and zero incorrect verified labels; its explicit usage and sandbox results
are fixtures, not model capability or actual Docker measurements. The real-model
CLI preserves canonical owner/day/global budgets, adds per-task/suite caps, uses
exact interactive approvals and cannot substitute canned execution evidence.
Unsupported fault injections and unperformed gates remain pending. A default
no-op async safety hook supports the separate safety rework without changing the
existing classifier. See `../evals/agent/README.md`, `AGENT_EVAL_RESULTS.json`
and the final gate in `VALIDATION.md`.

All seven harness work packages now have implemented software for the stated
tested boundaries. Live provider/model quality, actual Docker-host isolation and
PostgreSQL runtime remain owner gates; optional MCP transport, generic agent web
fetch, metered semantic retrieval and third-party scientific runtime packages
remain documented follow-up work. The harness does not establish parity with a
frontier model or product.

### Broader platform work

1. Maintain the consolidated CI gates; establish a deliberate release policy and branch protection.
2. Complete a human-reviewed literature demonstration with reference answers and citation-quality measurements.
3. Add an isolated queued scientific worker with approved dependencies, cancellation and recovery; preserve the existing fail-closed rule.
4. Build an approved scientific corpus and measure actual 1B CUDA training/recovery on budgeted hardware.
5. Evaluate native capability against held-out science/coding/tool benchmarks before promoting it in the model gateway.
6. Select one solver/domain and validate it against trusted reference cases before expanding disciplines.
7. Harden one production region, restore backups and pilot with real researchers before global expansion or 1T scale.

## Milestone 1 — Useful Medha: chat reliability foundation

A focused first implementation slice is being validated on `codex/milestone1-chat-reliability`.

- The browser SSE client now accepts one terminal event, ignores events after termination, handles multi-line SSE data fields, and reports a stream that closes without an explicit completion event as interrupted.
- Chat submission is guarded synchronously during conversation creation and edit/resend preparation, preventing rapid duplicate submissions.
- Conversation/project navigation and sign-out are guarded while a generation is active; conversation loading uses an epoch so stale asynchronous loads cannot overwrite a newer selection.
- The active assistant response is identified by its exact temporary message ID, so generation state is not accidentally applied to older assistant messages.
- After completion, cancellation, or an interrupted stream, the workspace attempts to reconcile the visible transcript with server-persisted messages.
- Added deterministic frontend tests for explicit stream completion, interrupted streams, and multi-line SSE payloads.

**Validation status:** GitHub Actions workflows were triggered for this branch. Their results must be inspected before treating this slice as accepted. This change does not claim that live model quality, provider credentials, browser end-to-end behaviour, production deployment, or full Milestone 1 acceptance have been verified. The existing model gateway, research, retrieval, memory and agent systems remain governed by their documented enablement flags, permissions and owner-run gates.
