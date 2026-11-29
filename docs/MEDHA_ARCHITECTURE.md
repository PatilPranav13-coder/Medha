# Medha architecture — current and target

Baseline 7c670fde23bbd47969690abf4784986ec1d92000. This is a target design for owner review, not an implemented architecture. Retain the canonical modular monolith (Next.js/React/TypeScript, FastAPI/SQLAlchemy/Alembic/PostgreSQL with SQLite test mode) and add separately isolated execution processes where necessary. No microservice proliferation.

## Current data flow

```mermaid
flowchart TD
 B[Next.js browser workspace] --> A[FastAPI owner-scoped routes]
 A --> P[(PostgreSQL or SQLite)]
 A --> F[Private file originals]
 A --> M[Model gateway]
 M --> N[Native checkpoint or configured baseline]
 A --> R[Scholarly discovery and extractive retrieval]
 R --> P
 A --> C[Trusted bounded calculation functions]
 C --> P
 A --> S[Template Studio and static preview]
 S --> P
 E[Offline evaluation harness] --> D[Isolated candidate containers]
```

No general agent worker exists in this diagram. Current computation is a synchronous trusted function; current model inference native branch yields a completed chunk; current Studio does not run arbitrary source. See [baseline architecture](WORKSPACE_ARCHITECTURE.md).

## Target product architecture

```mermaid
flowchart TD
 UI[Chat / Research / Studio / Engineering / Model Lab] --> API[FastAPI identity, tenant policy, API]
 API --> DB[(PostgreSQL durable state)]
 API --> STORE[(Private object storage)]
 API --> CTX[Context and retrieval]
 CTX --> DB
 CTX --> STORE
 API --> GW[Provider-independent streaming gateway]
 GW --> NATIVE[Native inference]
 GW --> BASE[Opt-in baseline provider]
 API --> PLAN[Agent planner and bounded scheduler]
 PLAN --> DB
 PLAN --> REG[Tool registry and approval policy]
 SK[Versioned skill registry] --> PLAN
 REG --> CON[Scoped connector broker]
 REG --> JOB[Durable jobs and leases]
 JOB --> WORK[Isolated code and science workers]
 JOB --> DOC[Document processing worker]
 WORK --> RESULT[Validated outputs and artifact versions]
 DOC --> STORE
 CON --> RESULT
 RESULT --> STORE
 RESULT --> DB
 RESULT --> API
 API --> EVAL[Observability, audit and evaluation]
 WORK --> EVAL
 GW --> EVAL
```

## Interfaces and component responsibilities

| Component | Current / retain | Target interface and responsibility | Dependency and acceptance |
|---|---|---|---|
| Workspace | frontend/src existing pages and theme | typed API client, accessible routes, chat/project state, event replay, artifact panel | MEDHA-001–004; browser acceptance and no duplicate submits |
| API | backend/app routers, dependency guards | versioned request schemas, owner checks, idempotency keys, typed errors | retain existing endpoints until migration; OpenAPI regression |
| DB & storage | SQLAlchemy, Alembic, originals with SHA-256 | transactions, versioned entities, event journal, tenant indexes, private object adapter | MEDHA-003/005/007/021; migrations and consistent restore |
| Gateway | app/services/ai.py, native_model.py | stream(request,cancel) -> typed event; capabilities, limits, provider health, usage/provenance | MEDHA-002/004/019; fixture provider and real checkpoint tests |
| Native runtime | native Transformer/tokenizer | incremental decoder with cancellation and bounded concurrency; version/hash pin, measured inference | MEDHA-002/019; no false token streaming; benchmark promotion |
| Context | conversations.py and retrieval.py | build(request, model budget) -> messages + source IDs + omissions; system instructions never silently lost | MEDHA-004; deterministic budget/tenant fixtures |
| Documents | projects.py, storage.py | submit -> processing state; bounded MIME/structure parsing, page/cell/region records | MEDHA-005/006; fixtures, limits, replay |
| Research | papers/reports/retrieval | search(query, scope); evidence IDs/locations; synthesis with claim mapping | MEDHA-006/015; reviewer-scored citations |
| Agent | workflows fixed run schema | AgentRun, AgentStep, AgentEvent, ToolInvocation, ApprovalRequest; plan DAG, budgets, state transitions | MEDHA-007/010; recover, cancel, verify actual task |
| Registry | trusted calculation allowlist | ToolSpec(id,version,input/output schema,effects,scopes,timeout,budget,environment) | MEDHA-008; invalid arguments and denied effects fail closed |
| Skills | none | versioned approved manifest with triggers, resource paths, procedure, validation and required tools | MEDHA-011; instructions never confer permissions |
| Connector broker | public-search adapters, no general broker | connect/authorize/discover/call/revoke; per-user project scopes; read/write separation | MEDHA-012; fake OAuth/connector, approval and revocation tests |
| Code worker | evaluation sandbox precedent | task envelope + scoped inputs, isolated image digest, log/result artifact, cancel/deadline | MEDHA-009/014; fail closed, no API-host execution |
| Scientific worker | trusted calculations | approved dependency image, input manifest, numerical checks, replay | MEDHA-009/016; independent reference results |
| Specialist simulation | analytical Brayton only | adapter pinned solver/version, inputs/units/assumptions, outputs/verification | MEDHA-017; reference cases and expert review |
| Artifacts | report and Studio artifact storage | typed content, origin, revision, preview/export, hashes | MEDHA-013/014; concurrent edits and safe previews |
| Evaluation | existing suites and offline harness | sealed tasks, independent checkers, latency/cost/quality reports | MEDHA-020; matching conditions, held-out scores |
| Security/ops | cookie auth, limits, audit, Compose | shared quotas, revocation, org policy, monitored backups and restore | MEDHA-021/022; restore drill, load/security review |

## Message flow and durable task flow

```mermaid
sequenceDiagram
 participant U as Browser
 participant A as API
 participant D as Database
 participant G as Gateway
 U->>A: Submit with idempotency key
 A->>D: Persist user message and generation record
 A->>G: Budgeted context and cancellation handle
 loop Model events
 G-->>A: Typed event with sequence
 A->>D: Persist event/checkpoint
 A-->>U: Stream event
 end
 A->>D: Atomically record terminal state and response version
 U->>A: Reconnect with last event cursor
 A-->>U: Replay authorized missing events / terminal state
```

Provider EOF without valid terminal signal is an interruption, not success. Native generation checks cancellation between tokens; no fabricated progress. Events have schema version, run ID, sequence, type, time and typed payload. Start/text_delta/tool_call/tool_result/usage/complete/error/cancelled are distinct. Use bounded event retention with durable final version and documented partial-output policy. Do not expose private reasoning traces.

```mermaid
stateDiagram-v2
 [*] --> queued
 queued --> planning
 planning --> running
 running --> awaiting_approval
 awaiting_approval --> running: Approved exact input hash
 running --> verifying
 verifying --> succeeded
 running --> failed
 verifying --> failed
 queued --> cancelled
 planning --> cancelled
 running --> cancelled
 awaiting_approval --> cancelled
 verifying --> cancelled
 failed --> queued: New attempt when safe
 succeeded --> [*]
 cancelled --> [*]
```

Claim a queued step transactionally using a lease and fencing token; heartbeat; expired safe-to-retry attempts get a new attempt; external effects with ambiguous outcomes pause for reconciliation, never blindly retry. Validate dependency DAG, max steps/depth/token/time/cost and permissions; log sanitized status, artifact references and hashes. Approval is actor/project/tool/version/input-hash/scope/expiry bound; recheck at dispatch. Output schemas and independent checks precede successful completion.

## Scientific execution and security boundary

```mermaid
flowchart LR
 H[Hypothesis + protocol + units] --> I[Immutable input manifest]
 I --> AP[Owner approval]
 AP --> W[Isolated worker]
 W --> O[Raw results + environment hash]
 O --> V[Independent reference checks]
 V --> REP[Versioned report and provenance]
 V --> FAIL[Failed or inconclusive record]
```

Workers non-root, ephemeral, pinned images, read-only base, CPU/RAM/PID/output/time quotas, network denied by default, scoped mounts, no Docker socket or broad credentials in generated programs. Runner control plane separate from API; deny when isolation unavailable. Preview executable content on separate origin without primary session cookies; enforce CSP and sandbox. Retrieved web/files/skill text are untrusted data; cannot override permission policy. Credentials live server-side in per-user scoped encrypted storage; logs never include tokens or private contents. Every external transfer explicit and auditable; no customer file enters training by default. Restore database and private object versions together; exercise recovery before real pilots.

## Model independence

Keep native checkpoint, corpus, experiment and evaluation infrastructure separate from product API. External adapters are development/comparison options only, clearly labeled, with explicit consent for private context. No provider fallback without policy and data-transfer authorization. Data prep can proceed independently of chat work; no GPU purchase or training without budget approval. Native 1T remains a separate research design after a measured small distributed proof.
