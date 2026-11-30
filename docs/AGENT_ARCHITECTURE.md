# Medha agent harness

This document specifies the implementation boundary, not measured model capability.
The canonical application remains `backend/app/` and `frontend/`. The legacy
`backend/main.py`, native training tracks and safety classifier are outside this change.

The later paper-and-dataset milestone extends this harness without replacing its
queue, approval, sandbox or verification boundaries. Its component/data/event
contract, threat model and validation sequence are specified in
[REPRODUCTION_WORKFLOW.md](REPRODUCTION_WORKFLOW.md). Frozen source references
and four mandatory checks connect uploads to a checked Studio revision and
immutable reports; no new table or dependency is introduced.

## Pre-flight evidence

Started from main `7c670fde23bbd47969690abf4784986ec1d92000` on
`feat/agent-harness`. Read the README, contributor rules, workspace architecture,
implementation status, validation and dependency decisions; reviewed the complete
canonical backend, workflow approvals/replay/reports, Studio, model catalogue and
native verification, candidate sandbox and root websearch implementation.

Fresh baseline with the existing Python 3.12.14 environment and Node 24.22.3:

| Suite | Passed | Skipped |
|---|---:|---:|
| `python -m pytest backend/tests` | 89 | 0 |
| `python -m unittest discover -s backend -p "test_*.py"` | 75 | 0 |
| `python -m unittest discover -s medha_local_llm/tests` | 30 | 0 |
| `python -m unittest discover -s websearch -p "test_*.py"` | 18 | 0 |
| `python -m unittest discover -s safety -p "test_*.py"` | 5 | 0 |
| `python -m unittest discover -s evals/redteam -p "test_*.py"` | 7 | 0 |
| `MEDHA_SKIP_DOCKER_TESTS=1 python -m unittest discover -s evals/capability -p "test_*.py"` | 18 | 6 |
| `cd frontend && npm test` | 4 | 0 |
| **Total** | **246** | **6** |

`npm ci` and `npm run lint` succeeded. The six skips are the existing Python/JS
container hidden-case, memory, loop and reference-solution tests; Docker is absent.
No live model, PostgreSQL host, paid service or meaningful training run was used.

## Components and authority

The authenticated API validates owner-scoped requests and enqueues work. It never
starts arbitrary code or mounts the Docker socket. A separately launched agent
worker claims database jobs, assembles context, calls the gateway, evaluates tool
requests, records observations and verification, and checkpoints. A separate sandbox
worker alone can start restricted containers. The UI reads durable events and sends
explicit pause, resume, cancellation and exact-action approval requests.

`MEDHA_AGENT_ENABLED=false` and `MEDHA_FRONTIER_ENABLED=false` are defaults.
Existing chat, model catalogue/native verification and computational routes retain
their contracts. New agent surfaces require both authentication and the agent flag.
Model profiles are operator configuration; users can select only enabled profiles
within their allowance. Credentials are read from environment variables at call
time, never from profile values or browser requests.

## Data model

All content-bearing rows carry an owner, directly or through a checked parent.
Migrations must upgrade and downgrade SQLite and PostgreSQL without altering frozen
historical revisions.

| Record | Purpose |
|---|---|
| Model profile | Provider, endpoint, model, token limits, prices, capabilities, tier, enabled state, environment variable name |
| User model allowance | Permitted tiers/profiles, per-day token/cost limits and preferences |
| Gateway usage | Every attempted call: owner, run, profile, tokens, estimated cost, latency, outcome and accounting quality |
| Budget counter/reservation | Atomic reservation and settlement at run, user-day and global-day scopes |
| Agent run | Owner/project, goal, criteria/version, bounds, allowed tools, flags, state, worker lease, checkpoint and partial/final report |
| Agent step | Ordered typed action, status, bounded previews, content hashes, timing, usage and recorded model output |
| Agent event | Durable ordered SSE payload; reconnect cursor independent of worker lifetime |
| Tool audit | Actor, tool, argument hash, permission/approval decision and result status |
| Sandbox job | Owner/run, immutable execution specification, claim lease, cancellation flag and bounded result |
| Context content | Owner/run-scoped full bounded content addressed by hash; previews may be truncated |
| Verification record | Check name/version, criteria hash, artifact hash, pass/fail/inconclusive, evidence and limitations |

Stored input/output content is private application data, not operational log data.
Known credential material must be removed or rejected before prompts/persistence;
provider exception bodies are never exposed. Operational logs contain identifiers,
counts, status codes and timing only.

## State and event schemas

Run states: `queued`, `running`, `waiting_approval`, `paused`, `succeeded`, `failed`,
`cancelled`, `budget_exhausted`. Terminal states preserve partial work and include a
verification summary. Task completion and verification status are separate fields.

Step types: `plan`, `model_call`, `tool_call`, `observation`, `verification`,
`checkpoint`. Each durable event has an integer sequence, run ID, type, timestamp
and bounded JSON payload. SSE uses sequence as `id`, type as `event` and JSON as
`data`; reconnects retrieve persisted events after the last received ID.

| Event | Payload purpose |
|---|---|
| `step_started`, `step_finished` | Step ID/type/status and bounded result summary |
| `text_delta` | Sanitized incremental text |
| `tool_call` | Tool identity and proposed validated arguments |
| `approval_required` | Exact action/criteria snapshot and approval hash |
| `verification` | Named check, result and stored evidence references |
| `budget` | Accounted and reserved tokens/cost against applicable bounds |
| `done` | Terminal state and report reference |
| `error` | Stable sanitized code and recoverability, never raw exceptions |

Gateway events normalize to `text_delta`, `tool_call`, `usage`, `stop`, `error`.
The non-streaming API consumes the same event stream. Provider documentation and
contract fixtures establish adapter shape; live smoke checks remain separate.

## Execution, recovery and budget policy

PostgreSQL claims use row locking with `SKIP LOCKED`; SQLite uses an atomic
conditional update/transaction. Leases and heartbeats allow abandoned work to be
recovered. Every step has a stable identity, and completion/checkpoint updates must
be transactional. Idempotent work may be retried. Uncertain non-idempotent effects
must be reconciled or paused for review, never blindly repeated. No claim of
universal exactly-once effects across external services is made.

Reserve a conservative maximum before every provider attempt at all three budget
scopes, including retries/fallbacks. Settle from trustworthy usage when available;
unknown usage is conservatively accounted. Concurrent calls must not spend the
same remaining allowance. Timeouts, step count, wall time, per-tool count and
repair count are independent bounds. No fallback can bypass tier/permission caps.
After streamed content starts, preserve partial output on failure rather than
silently append a second provider's answer.

Cancellation/pause is checked between actions and during provider/sandbox waits.
The sandbox worker removes a running container when cancellation is observed.
Replay consumes recorded model/tool observations without making provider calls or
repeating consequential effects; it is a debugging aid, not fresh verification.

## Context and verification

Budget = model window minus reserved output minus safety margin. Ordering is stable:
system, task/criteria, pinned notes, recent turns, evidence, tool observations.
Use a tokenizer when supplied; otherwise conservatively estimate UTF-8 content and
message/schema overhead. Large observations retain head/tail previews and an
owner-scoped hash reference for bounded retrieval. Compaction must preserve the
goal, decisions, open questions, files, constraints and every evidence ID; reject
an invalid summary and retain the original transcript.

All retrieved/uploaded/tool/MCP text is labelled untrusted data with escaped
delimiters. Taint persists through summaries and memory. Delimiters are guidance,
not an authorization boundary. Tool execution is authorized independently of model
text. High-risk tools need exact-action approval when context is tainted, even if
pre-approved more generally. A model cannot approve itself.

Verification records bind checks to specific criteria and artifact versions. A
changed artifact invalidates affected checks. No empty set of checks can make a
report verified. Citation existence and quotation matching do not prove claim
support; model review is fallible evidence, not proof. Numerical validation must
use independent references and explicit units where applicable. Inconclusive
results remain unverified; failures trigger only a bounded repair loop.

## Threat model and residual risks

Attackers may submit malicious goals, files, filenames, documents, tool outputs,
web pages or code; guess another owner's IDs; race requests; flood outputs; induce
expensive model loops; exploit dependencies, runtime/container flaws or crashes.

Controls include authentication and owner predicates on every access, default-off
flags, schema validation, narrow tool allowlists, exact hashed approvals, atomic
budgets, bounded storage/output, no secrets in candidate environments, no execution
in requests, isolated workspaces, and persisted audit/verification evidence.

Containers use local pinned images with no runtime pulls; no network; read-only
root; non-root UID; dropped capabilities; no-new-privileges; CPU/memory/swap/PID/
time/output/workspace limits. Dependency installation occurs only while building
operator-reviewed images. Docker isolation shares a host kernel and is not an
absolute security boundary. A dedicated worker host, rootless Docker, or gVisor
can reduce exposure and require their own operational validation. Never mount the
Docker socket in the API container.

Root websearch guards must be preserved. Its current DNS validation and connection
resolution are separate, leaving a DNS-rebinding race. Optional unrestricted
agent web fetch must remain unavailable until that boundary is addressed; fixed
scholarly providers and existing source search are distinct integration options.

## Build and acceptance order

1. WP1 gateway, profiles, allowance/budgets/ledger, adapter fixtures and smoke CLI.
2. WP2 durable agent state, worker, replay, approvals, authenticated API and console.
3. WP3 separate sandbox queue/worker, workspace tools, Compose and Docker gates.
4. WP4 context assembly, content store, compaction, notes and project retrieval.
5. WP5 validated tool registry, permissions, audits and built-in integrations.
6. WP6 version-bound verifiers and bounded repair with honest reports.
7. WP7 at least 20 deterministic agent/security tasks, metrics and real-model mode.

Each work package has one commit after all existing suites and its new tests pass.
No new dependency is introduced without the requested approval. P1 MCP may remain
an explicitly documented adapter seam. Live provider smoke, real-model quality,
Docker-host escape tests and PostgreSQL execution are reported only when actually
run; otherwise include owner commands and `PENDING OWNER RUN`.

## Evaluation and policy seams

The versioned `evals/agent` corpus runs 26 explicit expected-outcome tasks against
the canonical worker and its persistence/authorization boundaries. Finite model
scripts pass through the actual Gateway ledger; fake execution accepts only known
artifact hashes. The report records real local elapsed time and explicitly
scripted usage/cost. Its verified-label gate inspects current stored proof records.
See `AGENT_EVAL_RESULTS.json` for the retained offline measurement.

An explicit real-mode CLI keeps fixture data isolated while using the consenting
owner's canonical model allowance and usage ledger. An additional suite cap is
serialized across calls; new fixture runs cannot renew it. Exact proposals need
owner review, and actual Docker execution is required where applicable. Unsupported
injected faults and unavailable evidence remain pending, with no fake fallback.

The separate safety rework can inject `safety_check(message)` through the worker's
bounded async policy hook. The default is a no-op. Goal/action denials stop before
provider calls or tool effects, and allows cannot override the existing controls.
No claim about output classification or broader safety quality follows from
implementing this interface.
