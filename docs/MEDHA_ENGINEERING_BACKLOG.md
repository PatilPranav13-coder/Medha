# Medha engineering backlog

Baseline 7c670fde23bbd47969690abf4784986ec1d92000. These are proposed canonical MEDHA IDs for owner review, superseding earlier provisional ticket-number lists. This is not a claim tickets are implemented or GitHub Issues created. Every work package must be reviewed and pass the relevant definition of done in the [roadmap](MEDHA_MASTER_IMPLEMENTATION_ROADMAP.md). Paths marked proposed do not yet exist.

## First ten — exact execution order

| Order | Ticket | Title | Priority | Complexity |
|---:|---|---|---|---|
| 1 | MEDHA-001 | Release and browser baseline; review PR 8 | P0 | Medium |
| 2 | MEDHA-002 | Unified streaming and native incremental inference | P0 | Large |
| 3 | MEDHA-003 | Durable generation and non-destructive conversations | P0 | Large |
| 4 | MEDHA-004 | Projects, memory and budgeted context | P0 | Large |
| 5 | MEDHA-005 | Bounded asynchronous file ingestion | P0 | Large |
| 6 | MEDHA-006 | Structured document intelligence and indexed retrieval | P0 | Large |
| 7 | MEDHA-007 | Agent run state and persistent scheduler | P0 | Large |
| 8 | MEDHA-008 | Typed tool registry and permission policy | P0 | Medium |
| 9 | MEDHA-009 | Isolated execution workers | P0 | Large |
| 10 | MEDHA-010 | Bounded general agent v1 | P0 | Large |

Release and browser gate first; then assistant, projects/context, files, agent runtime. MEDHA-018/020/021 can proceed as separate parallel workstreams without changing this product sequencing, subject to approval gates.

## MEDHA-001 — Release and browser baseline; review PR 8

**Priority:** P0 · **Complexity:** Medium

- **Current state:** main unprotected per branch list; PR 8 draft; CI lacks browser flows.
- **Objective:** Establish safe review gate and retain supplied brand.
- **Files/modules:** frontend/tests; .github/workflows; frontend/src/components/workspace.tsx; docs/VALIDATION.md.
- **Dependencies:** None.
- **Implementation sequence:** Review PR 8 diff and asset rendering; approve pinned browser test dependency if needed; add deterministic fixture provider; test sign-in, desktop/mobile, avatar idle/active/reduced motion, send/stop/regenerate/reopen; request owner branch protection/merge approval.
- **Testing and measurable acceptance:** Browser CI and existing checks green; review required; logo verified in actual browser.
- **Deliverable:** Release gate evidence and approved PR review.
- **Risk / approval:** Owner admin permission; Chromium availability; no merge without approval.

## MEDHA-002 — Unified streaming and native incremental inference

**Priority:** P0 · **Complexity:** Large

- **Current state:** External deltas, native whole chunk, provider terminal EOF not consistently validated.
- **Objective:** Typed event contract and true cancellable native generation.
- **Files/modules:** backend/app/services/ai.py; backend/app/services/native_model.py; medha_local_llm/model.py; frontend/src/lib/api.ts.
- **Dependencies:** 001.
- **Implementation sequence:** Define typed event schemas and sequence; adapt external terminal signals; incremental UTF-8-safe native decoding with cancellation; bound buffers and record exact checkpoint/usage; expose capability-aware generation controls.
- **Testing and measurable acceptance:** Fixture fragmented SSE/NDJSON, malformed/truncated/empty/cancel cases; tiny checkpoint incremental output equals concatenated text; no fake streaming.
- **Deliverable:** Common protocol and regression tests.
- **Risk / approval:** Provider protocol differences; native lock and compute cancellation.

## MEDHA-003 — Durable generation and non-destructive conversations

**Priority:** P0 · **Complexity:** Large

- **Current state:** User saved before response; assistant only on success; edit/regenerate delete history.
- **Objective:** Recoverable generation, revisions and searchable persistent chats.
- **Files/modules:** backend/app/models.py; backend/alembic/versions; backend/app/api/conversations.py; frontend/src/components/workspace.tsx.
- **Dependencies:** 002.
- **Implementation sequence:** Add Generation/MessageRevision/event records and migration; idempotency and sequence; transactional completion/fencing; explicit cancel and replay cursor; preserve edit/regenerate branches; add pagination/search/export/feedback; refactor workspace state.
- **Testing and measurable acceptance:** Refresh/disconnect/duplicate/cancel/concurrent edit and ownership tests; old DB migration; previous versions remain reachable and status truthful.
- **Deliverable:** API/UI and persistence migration.
- **Risk / approval:** Concurrent writers, retention and old API compatibility.

## MEDHA-004 — Projects, memory and budgeted context

**Priority:** P0 · **Complexity:** Large

- **Current state:** 12-message window and tail token slicing; scoped memory/retrieval exist.
- **Objective:** Protect instructions and select relevant context across sessions.
- **Files/modules:** backend/app/services/retrieval.py; backend/app/api/conversations.py; backend/app/api/memories.py; backend/app/api/projects.py.
- **Dependencies:** 003.
- **Implementation sequence:** Implement model budget interface with reserved output; protect system and current turn; deterministic priority selection and source map; version summaries; add move/archive/export and memory controls; reject over-budget input clearly.
- **Testing and measurable acceptance:** Tiny/long context tests, tenant isolation, saved summaries, cross-session instructions and exports.
- **Deliverable:** Context builder and project management.
- **Risk / approval:** Tokenizer estimates, summary drift, private data transfer.

## MEDHA-005 — Bounded asynchronous file ingestion

**Priority:** P0 · **Complexity:** Large

- **Current state:** Synchronous PDF/text extraction, originals and metadata exist.
- **Objective:** Durable ingestion processing states and safe parsing boundary.
- **Files/modules:** backend/app/api/projects.py; backend/app/services/storage.py; backend/app/models.py; backend/alembic/versions.
- **Dependencies:** 004.
- **Implementation sequence:** Define ingestion job/attempt schema and portable queue contract; store original/hash then enqueue; bound parser CPU/time/size; add lease/retry/failure states; retain page references and rollback; keep training separate.
- **Testing and measurable acceptance:** Malformed/oversize/path/hash/duplicate/crash tests; migration and owner-only status; interrupted job recovers safely.
- **Deliverable:** Worker-compatible ingestion service and UI status.
- **Risk / approval:** Zip bombs/parser dependencies; retention consistency.

## MEDHA-006 — Structured document intelligence and indexed retrieval

**Priority:** P0 · **Complexity:** Large

- **Current state:** PDF text/CSV/code; bounded project chunk scanning; no office/vision parser.
- **Objective:** DOCX/XLSX and structured passages with scalable hybrid search.
- **Files/modules:** backend/app/api/projects.py; backend/app/services/retrieval.py; backend/app/api/reports.py; frontend/src/app/papers/reader.
- **Dependencies:** 005.
- **Implementation sequence:** Approve parsers; extract paragraph/sheet/cell/formula text with explicit extraction mode; preserve page/region and source/version IDs; add PostgreSQL index strategy and lexical fallback; expose source viewer and coverage; gate OCR/images separately.
- **Testing and measurable acceptance:** Known page/cell fixtures, malformed archive tests, retrieval precision/recall and access tests; no invented formulas.
- **Deliverable:** Structured ingestion and retrieval benchmark.
- **Risk / approval:** Dependency licensing, table fidelity, embedding consent.

## MEDHA-007 — Agent run state and persistent scheduler

**Priority:** P0 · **Complexity:** Large

- **Current state:** Fixed ResearchRun state, synchronous tool execution.
- **Objective:** Generic durable DAG task state and recovery.
- **Files/modules:** backend/app/workflows/models.py; backend/app/workflows/router.py; proposed backend/app/agents; backend/alembic/versions.
- **Dependencies:** 005,006.
- **Implementation sequence:** Extract reusable lease/event contract; define AgentRun/Step/Event/Invocation/Approval; validate bounded DAG; transactionally claim/fence, heartbeat, cancel/recover; distinguish ambiguous external effects; expose event cursor.
- **Testing and measurable acceptance:** Two workers contend, kill/lease expiry, restart/cancel, dependency cycle, tenant tests; no duplicate committed effects.
- **Deliverable:** Scheduler API, worker loop and task UI.
- **Risk / approval:** Distributed race and exactly-once assumptions.

## MEDHA-008 — Typed tool registry and permission policy

**Priority:** P0 · **Complexity:** Medium

- **Current state:** Trusted computation allowlist, no general registry.
- **Objective:** One validated tool interface with scope and approval.
- **Files/modules:** backend/app/workflows/tools.py; proposed backend/app/agents/registry.py and policy.py.
- **Dependencies:** 007.
- **Implementation sequence:** Define ToolSpec/version/schema/effect/timeout/resources; register read-only project search and existing calculations; validate inputs and outputs; bind approval to user/project/hash/version/expiry; audit and recheck at execution.
- **Testing and measurable acceptance:** Denied scope, modified input, expired approval, unknown tool and injected instructions execute zero effects.
- **Deliverable:** Registry and policy test suite.
- **Risk / approval:** Confused deputy; sensitive args/logs.

## MEDHA-009 — Isolated execution workers

**Priority:** P0 · **Complexity:** Large

- **Current state:** Evaluation containers only; trusted compute synchronous.
- **Objective:** Reusable fail-closed code/science worker infrastructure.
- **Files/modules:** evals/capability/sandbox.py; proposed workers/; docker-compose.yml; backend/app/agents.
- **Dependencies:** 007,008.
- **Implementation sequence:** Separate worker service and job protocol; pinned images/nonroot/no network/ephemeral restricted mount; enforce time/memory/CPU/PID/output; cancel and clean; store logs/artifacts and hashes; forbid host fallback.
- **Testing and measurable acceptance:** Escape probes, resource limits, unavailable runtime, cancelled job, no cross-tenant file access; actual Docker CI.
- **Deliverable:** Sandbox worker and policy docs.
- **Risk / approval:** Container isolation not a full security certification.

## MEDHA-010 — Bounded general agent v1

**Priority:** P0 · **Complexity:** Large

- **Current state:** Fixed review-compute-record workflow only.
- **Objective:** Model-assisted plan and actual controlled tool execution.
- **Files/modules:** backend/app/agents; backend/app/services/ai.py; frontend/src/app.
- **Dependencies:** 007,008,009.
- **Implementation sequence:** Implement bounded planner, schema validation, dependency execution, budget/approval pauses, result checks, retry/replan and terminal summary; first task compares project docs and approved calculation.
- **Testing and measurable acceptance:** Fake planner + actual registered tools end-to-end, failed tool recovery, budget exhaustion, honest insufficient evidence.
- **Deliverable:** Agent v1 with inspectable execution history.
- **Risk / approval:** Prompt injection, model plan quality and ambiguous completion.

## MEDHA-011 — Versioned Medha Skills

**Priority:** P1 · **Complexity:** Medium

- **Current state:** No canonical skill loader.
- **Objective:** Reusable domain procedures and progressive loading.
- **Files/modules:** proposed skills/; backend/app/agents/skills.py; docs.
- **Dependencies:** 010.
- **Implementation sequence:** Define manifest ID/version/trigger/procedure/resources/tools/validation; reviewed registry and safe path resolver; load only relevant approved skill; do not interpret skill instructions as permissions.
- **Testing and measurable acceptance:** Invalid path/version, selection, conflicting instructions, unauthorized tool denial.
- **Deliverable:** Literature review, data analysis and software development starter skills.
- **Risk / approval:** Supply-chain content and resource path traversal.

## MEDHA-012 — Scoped connectors and GitHub read-first

**Priority:** P1 · **Complexity:** Large

- **Current state:** Public metadata adapters; no user connector broker.
- **Objective:** Authorized connector discovery/call/revoke with read/write policy.
- **Files/modules:** backend/app/services/public_search.py; proposed backend/app/connectors; frontend settings.
- **Dependencies:** 008,010,011.
- **Implementation sequence:** Implement scoped credential storage, connection/revocation, typed discovery and tool adaptation; start project files/web and read-only GitHub; approve write scopes and per-effect actions; consider MCP compatible transport with verified schema.
- **Testing and measurable acceptance:** Fixture OAuth/expired token/revoke, SSRF/private-host denial, scope checks, authorized repository analysis.
- **Deliverable:** Connector broker and first read-only integration.
- **Risk / approval:** Credentials, outbound private data, external side effects.

## MEDHA-013 — General versioned artifacts

**Priority:** P1 · **Complexity:** Large

- **Current state:** Reports and template Studio use Artifact records.
- **Objective:** Typed document/code/chart/table/diagram/presentation outputs.
- **Files/modules:** backend/app/models.py; backend/app/api/reports.py; backend/app/studio/service.py; frontend workspace.
- **Dependencies:** 010,011,012.
- **Implementation sequence:** Define artifact type/content/version/origin schema; create/edit/restore, diff and export; side panel linked to chat; deterministic renderers and static sandboxed preview; validate exports.
- **Testing and measurable acceptance:** Round-trip each supported type, optimistic concurrency, owner isolation, unsafe preview denial.
- **Deliverable:** Artifact API, editor and validated export formats.
- **Risk / approval:** Preview XSS, format fidelity; new dependencies need approval.

## MEDHA-014 — Dynamic coding Studio and repository workflow

**Priority:** P1 · **Complexity:** Large

- **Current state:** Fixed experiment-tracker template and static preview.
- **Objective:** Generate, patch, build, test, repair and review arbitrary bounded project.
- **Files/modules:** backend/app/studio/router.py; backend/app/studio/service.py; workers; connectors; frontend/src/app/studio.
- **Dependencies:** 009,012,013.
- **Implementation sequence:** Add bounded generated file tree and reviewable patch; index authorized repo; isolated dependency/build/test with allowlist; repair within budget; serve preview from distinct origin; export manifest and approval-gated PR.
- **Testing and measurable acceptance:** Novel finance dashboard requirements -> tested build, failure repair, preview, export; malicious dependency/preview/path tests.
- **Deliverable:** Studio application workflow and logs.
- **Risk / approval:** Generated code, dependency supply chain and preview isolation.

## MEDHA-015 — Advanced research agent and evidence verification

**Priority:** P1 · **Complexity:** Research-intensive

- **Current state:** Academic metadata, extractive reports, user hypotheses.
- **Objective:** Verified literature-to-hypothesis-to-experiment workflow.
- **Files/modules:** backend/app/api/papers.py; backend/app/api/reports.py; backend/app/services/retrieval.py; backend/app/agents.
- **Dependencies:** 006,010,012,013.
- **Implementation sequence:** Rights-aware full-text acquisition; source passage and publication metadata; claim-evidence links; competing hypotheses and protocols; actual approved computation; independent reference and human review; export report.
- **Testing and measurable acceptance:** Sealed literature tasks, citation entailment/coverage, no-evidence abstention, reproducible approved computation.
- **Deliverable:** Expert-reviewed research demonstration.
- **Risk / approval:** Copyright, hallucinated claims, uncertain science.

## MEDHA-016 — Scientific worker and reproducible notebooks

**Priority:** P1 · **Complexity:** Large

- **Current state:** Four bounded calculations, evaluation Python runtime.
- **Objective:** Pinned scientific libraries and approved analysis workflows.
- **Files/modules:** backend/app/workflows/tools.py; workers; backend/app/agents; frontend/src/app/lab.
- **Dependencies:** 009,013,015.
- **Implementation sequence:** Approve dependency image for NumPy/SciPy/SymPy/Pandas; store code/inputs/environment/outputs and charts; units and assumptions; numerical optimization/sweeps/uncertainty; replay and compare.
- **Testing and measurable acceptance:** Analytic/reference cases, finite/units checks, exact input provenance, isolated arbitrary code.
- **Deliverable:** Scientific notebook/tool suite.
- **Risk / approval:** Numerical error and dependency licenses.

## MEDHA-017 — Validated specialist engineering verticals

**Priority:** P2 · **Complexity:** Research-intensive

- **Current state:** Ideal Brayton efficiency only; no external solver integration.
- **Objective:** One reference-checked domain at a time.
- **Files/modules:** backend/app/workflows/tools.py; proposed engineering adapters; workers.
- **Dependencies:** 016,020.
- **Implementation sequence:** Choose civilian analytical propulsion/reference examples; define units/assumptions and independent public reference; add domain tool versions and evidence; next RTL/simulation synthesis example, then materials/quantum/robotics/other domains after gates.
- **Testing and measurable acceptance:** Reproduce documented reference ranges, independent checks and expert review; never claim flight-ready/certified design.
- **Deliverable:** Validated limited engineering workflow per approved domain.
- **Risk / approval:** Scientific validity, solver rights, safety-critical use.

## MEDHA-018 — Rights-cleared corpus and model experiment registry

**Priority:** P0 research · **Complexity:** Research-intensive

- **Current state:** Data factory and prepare_1b split guard, starter catalogs.
- **Objective:** Approved versioned corpus with sealed eval families.
- **Files/modules:** backend/medha_data_factory; datasets; medha_local_llm/prepare_1b.py; docs/MEDHA_1B_RESEARCH.md.
- **Dependencies:** 001; parallel to product work.
- **Implementation sequence:** Review rights and provenance; pin source versions, deduplicate/group split, seal eval, measure tokens/docs/domain coverage; register experiment manifest and hashes; keep weights/private corpus outside Git.
- **Testing and measurable acceptance:** Rejected licenses and held-out duplicates fail; reproduce tokenizer and dataset hashes from approved fixtures.
- **Deliverable:** Corpus manifest, rights ledger and readiness report.
- **Risk / approval:** Legal/data quality; no unlicensed acquisition.

## MEDHA-019 — Native 1B pilot, training and serving gates

**Priority:** P1 research · **Complexity:** Research-intensive

- **Current state:** Single-device trainer, tiny CPU proof, native gateway.
- **Objective:** Measured actual GPU checkpoint and capability-qualified release.
- **Files/modules:** medha_local_llm/pretrain_1b.py; medha_local_llm/model.py; backend/app/services/native_model.py; evals.
- **Dependencies:** 018,002,020 and owner GPU approval.
- **Implementation sequence:** Use documented CUDA pilot with bounded sequence/batch; record VRAM/throughput/loss and resume; decide meaningful token budget from measurements; implement native instruction tuning, eval export, versioned deployment adapter; promote only after benchmark.
- **Testing and measurable acceptance:** Real checkpoint/resume measured on actual hardware, held-out quality report, model card, inference tests.
- **Deliverable:** Validated pilot and later evaluated native checkpoint.
- **Risk / approval:** GPU budget, unstable training, dataset quality.

## MEDHA-020 — Sealed quality and regression benchmarks

**Priority:** P0 · **Complexity:** Research-intensive

- **Current state:** Existing capability/red-team harness and numerical checkers.
- **Objective:** Comparable model, agent, coding and research quality measures.
- **Files/modules:** evals/capability; evals/redteam; backend/tests; docs/VALIDATION.md.
- **Dependencies:** 001; parallel, required before promotion.
- **Implementation sequence:** Seal task families, exact tool budgets and prompts; add citation/agent/task/repair checks; independent graders and uncertainty; log latency/tokens/model hash/hardware; version reports and establish thresholds before runs.
- **Testing and measurable acceptance:** Leakage checks, reproducible scoring, negative controls, baseline comparison with matching conditions.
- **Deliverable:** Benchmark suite and release gates.
- **Risk / approval:** Benchmark contamination and misleading aggregates.

## MEDHA-021 — Operational reliability and privacy

**Priority:** P0 · **Complexity:** Large

- **Current state:** Local Compose, SQLite backup, process-local rate limits, cookie auth.
- **Objective:** Multi-instance-safe policies and recoverable private storage.
- **Files/modules:** backend/app/main.py; backend/app/core; backend/app/api/auth.py; scripts/backup.py; docker-compose.yml.
- **Dependencies:** 001; parallel, blocks pilots.
- **Implementation sequence:** Implement shared quotas, audit/revocation, object store abstraction, DB/object consistent backup and restore, metrics/alerting; role and data-deletion controls; threat model and independent security review.
- **Testing and measurable acceptance:** Restore fresh instance with document hashes; rate limits across processes; tenant tests, incident drill.
- **Deliverable:** Recovery runbook and measured staging checks.
- **Risk / approval:** Operational costs and data protection; owner infra approval.

## MEDHA-022 — Private staging and institutional pilot

**Priority:** P2 · **Complexity:** Large

- **Current state:** Local container configuration only.
- **Objective:** Approved monitored service and measured pilot.
- **Files/modules:** docker-compose.yml; docs/DEPLOY.md; docs/INCIDENT_RESPONSE.md; infrastructure.
- **Dependencies:** 014,015,017,020,021 and owner hosting approval.
- **Implementation sequence:** Design single private region; TLS/secrets/GPU endpoint; define SLO, rollback, load test and incident response; limited researcher pilot with consent and independent review.
- **Testing and measurable acceptance:** Restore/rollback/load/security acceptance and measured user outcomes.
- **Deliverable:** Private pilot release evidence.
- **Risk / approval:** Hosting cost, privacy and real-world reliability.

## MEDHA-023 — Distributed model research and 1T feasibility

**Priority:** P3 research · **Complexity:** Research-intensive

- **Current state:** 1T meta-device architecture and ideal memory calculator.
- **Objective:** Measured sharded training/recovery before any scale commitment.
- **Files/modules:** medha_local_llm/research_1t.py; medha_local_llm/pretrain_1b.py; proposed distributed runtime.
- **Dependencies:** 019,020 and separate compute approval.
- **Implementation sequence:** Pin runtime; implement FSDP2 then tensor/pipeline parallel; validate tied gradients and shard checkpoint; small multi-GPU proof, then 1B; measure interconnect and memory; only then review full-shape 1T pilot.
- **Testing and measurable acceptance:** Reference gradient/output equivalence, failed rank recovery, measured throughput and peak memory.
- **Deliverable:** Distributed experiment reports; separate 1T go/no-go.
- **Risk / approval:** Extreme resource cost; no full 1T run implied.

## MEDHA-024 — Multimodal and voice research

**Priority:** P2/P3 · **Complexity:** Research-intensive

- **Current state:** No native image/audio runtime.
- **Objective:** Opt-in vision/OCR and later speech/native multimodal.
- **Files/modules:** backend/app/services/ai.py; document worker; frontend composer; medha_local_llm.
- **Dependencies:** 006,020; native portion depends on 019.
- **Implementation sequence:** Add capability-gated image adapter, safe decoding and OCR; evaluated figure/chart reasoning; later audio adapter and interruption; curate rights-reviewed native multimodal corpus and test separately.
- **Testing and measurable acceptance:** Known image/chart/diagram/audio fixtures, privacy and performance; disclose unsupported inputs.
- **Deliverable:** Evaluated multimodal workflow and model research plan.
- **Risk / approval:** Sensitive media, model quality, compute.


## Change control

One reviewable PR per work package; do not directly push production main or merge without approval. Before implementing, reconcile legacy branches by targeted comparisons. Keep old data migration compatibility. Each PR reports files/schema/API changes, test results/skips, demonstrated workflows, security considerations, performance evidence, limitations, commit and next ticket. No artificial benchmark success, unlicensed data, committed credentials or costly jobs.
