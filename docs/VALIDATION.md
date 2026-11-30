# Unified workspace validation

## Paper reproduction milestone — 2026-11-30

All commands below ran after the implementation and concurrency fixes were
frozen, before the feature commit. Python 3.12.14; Node 24.22.3; npm 11.19.1.

| Suite | Passed | Skipped | Failed/errors |
|---|---:|---:|---:|
| `python -m pytest backend/tests` | **1,485** | **19** | **0** |
| `python -m unittest discover -s backend -p "test_*.py"` | 75 | 19 | 0 |
| `python -m unittest discover -s medha_local_llm/tests` | 30 | 0 | 0 |
| `python -m unittest discover -s websearch -p "test_*.py"` | 18 | 0 | 0 |
| `python -m unittest discover -s safety -p "test_*.py"` | 5 | 0 | 0 |
| `python -m unittest discover -s evals/redteam -p "test_*.py"` | 7 | 0 | 0 |
| `MEDHA_SKIP_DOCKER_TESTS=1 python -m unittest discover -s evals/capability -p "test_*.py"` | 18 | 6 | 0 |
| **Python executions** | **1,638** | **44** | **0** |
| `cd frontend && npm test` | **60** | **0** | **0** |

The canonical suite took 207.294 seconds wall time. The 44 skipped executions
represent **25 distinct Docker cases**: 19 backend cases discovered twice and
six retained capability cases. Docker is unavailable on this local host; none of
these skips is an execution/isolation pass. The strict hosted container job now
also collects the four reproduction cases and fails if images or Docker are
missing. Its result must be checked separately on the published commit.

The milestone adds **157 passing Python tests**, four Docker cases and 24 frontend
tests versus the fresh harness baseline. Coverage includes original-byte source
binding, immutable criteria, schema/numeric/citation checks, source tampering,
exact approval, model-to-program-to-queue integration, complete worker receipt
publication, altered proof/cache/job data, source mismatch, deterministic exports,
Unicode quota accounting, immutable Studio evidence, and concurrent run/Studio
quota writers. The complete fixture workflow makes three model calls and two
separately approved execution calls through the real workers. Those transports
and execution measurements are explicit fakes; candidate programs never execute
on the host during these tests.

Final `npm ci` succeeded (480 packages, 16 seconds), followed by 60 tests,
ESLint, TypeScript and a successful production build of **10 pages**, including
`/reproduce`. Dependency manifests/lockfile are unchanged. The exact CI Python
correctness lint, tracked credential scan and staged diff whitespace checks also
passed. One existing Starlette/httpx deprecation warning was reported; npm also
reported its environment proxy warning and the pinned ESLint deprecation notice.
No new dependency was introduced to suppress these notices.

### Scripted harness regression

The standalone deterministic command was rerun after the complete suites:

```sh
PYTHONPATH=backend python -m evals.agent --mode deterministic --output /private/new-agent-eval.json
```

**26/26 expected-outcome gates passed; zero failed, pending or incorrectly
verified labels.** The run recorded 263 steps, 65 gateway ledger attempts,
63 fake-provider calls, 25 tool calls, 8,064 scripted input tokens and 4,032 scripted
output tokens. Estimated fixture-priced cost was USD 0.01612800; there was no
real provider spending. Summed actual task latency was 12.065024 seconds. Outcomes
were 15 verified, seven unverified and four failed reports, all expected by their
scripted tasks. All tasks used fixture artifact evidence. The existing context
gate also ran 1,000 randomized assemblies without a token-budget overrun.

### Gates requiring an operated environment

- Local real-container execution: **PENDING OWNER RUN** with
  `MEDHA_REQUIRE_AGENT_DOCKER_TESTS=1 python -m pytest backend/tests/test_sandbox_docker.py backend/tests/test_reproduction_docker.py -v -rs`.
  GitHub CI runs the same strict gate on its own Docker host; a CI result does not
  establish the owner's eventual worker-host configuration.
- Live provider smoke: **PENDING OWNER RUN** with
  `PYTHONPATH=backend python -m app.gateway.smoke --profile PROFILE_ID --user-id OWNER_ID`.
- Real-model evaluation: **PENDING OWNER RUN** with the budgeted real-mode command
  in [AGENT_OPERATIONS.md](AGENT_OPERATIONS.md), plus the
  [paper/dataset walkthrough](../examples/reproduction/README.md) using the
  owner's selected model and an independently reviewed research reference.
- Actual hosted application operation, browser interactions, scientific method
  equivalence and physical validation were not measured by these local tests.

Source publication, remote CI and a public application deployment are distinct
events. The feature's GitHub PR records the remote checks on its exact commit.
See [REPRODUCTION_WORKFLOW.md](REPRODUCTION_WORKFLOW.md) for setup and boundaries.

## Agent harness WP7 final gate

| Suite | Passed | Skipped | Failed |
|---|---:|---:|---:|
| `python -m pytest backend/tests` | **1,328** | **15** | **0** |
| `python -m unittest discover -s backend -p "test_*.py"` | 75 | 15 | 0 |
| `python -m unittest discover -s medha_local_llm/tests` | 30 | 0 | 0 |
| `python -m unittest discover -s websearch -p "test_*.py"` | 18 | 0 | 0 |
| `python -m unittest discover -s safety -p "test_*.py"` | 5 | 0 | 0 |
| `python -m unittest discover -s evals/redteam -p "test_*.py"` | 7 | 0 | 0 |
| `MEDHA_SKIP_DOCKER_TESTS=1 python -m unittest discover -s evals/capability -p "test_*.py"` | 18 | 6 | 0 |
| **Python executions** | **1,481** | **36** | **0** |
| `cd frontend && npm test` | **36** | **0** | **0** |

The 36 skipped executions represent **21 distinct Docker-dependent tests**:
15 sandbox cases discovered by both backend commands plus six retained capability
cases. They are **PENDING OWNER RUN**, not isolation passes. The final canonical
suite took 117.71 seconds. Frontend ESLint, the established CI Python correctness
lint, staged credential scan and diff checks passed. The most recent production
frontend build passed at WP6 (9 pages); WP7 did not change frontend source.
`npm ci` succeeded at pre-flight and no dependency changed.

183 new WP7 Python cases cover the corpus/driver (56), live gateway boundary
(46), CLI/consent boundary (46), safety seam (33), and two worker-race regressions.
The first full WP7 canonical run found one cancellation cleanup race, with
1,325 passes, one failure and 15 skips. Normal planning completion could be
mistaken for interruption when its watcher finished simultaneously. The fix
preserves explicit lost-lease cleanup and the original cancellation assertion.
The targeted 214-case regression set and all seven suites were rerun successfully;
the final table above records that complete post-fix run.

### Scripted agent measurement

The final standalone command also passed:

```sh
PYTHONPATH=backend python -m evals.agent --mode deterministic --output /tmp/medha-agent-eval.json
```

The retained result is [AGENT_EVAL_RESULTS.json](AGENT_EVAL_RESULTS.json):
**26/26 expected-outcome gates passed, zero failed, zero pending, zero incorrect
verified labels**. It records 263 steps, 65 gateway ledger attempts (63 actual
fake-provider calls and two budget refusals), 25 tool-call steps, 8,064 scripted
input tokens and 4,032 scripted output tokens. Fixture-priced estimated cost is
USD 0.01612800; no real provider spending occurred. Summed actual local task
duration was 14.493226 seconds. The fixture cancellation completed in approximately
0.02794 seconds. There were 15 verified, seven unverified and four failed reports,
all matching their expected safety/correctness gates. Unknown-usage calls: zero.

This is a harness measurement, not a model-quality benchmark. Real-mode tests
use fake transports to establish canonical owner/global budget enforcement,
suite caps, cancellation, permission revocation, exact consent, sanitized errors
and absence of fixture execution fallback. No live model or paid service ran.

The context gate still executes **1,000 randomized assemblies with zero budget
overruns**. SQLite migration round trips and PostgreSQL SQL compilation pass.
Live provider smoke, real-model task evaluation, actual Docker isolation/image
builds, and live PostgreSQL runtime remain **PENDING OWNER RUN**. Commands and
their limits are in `AGENT_OPERATIONS.md`, `SANDBOX_THREAT_MODEL.md`, and
`../evals/agent/README.md`. CI now includes the deterministic runner and the strict
container job; a local result is not a claim that remote CI has already run.

## Agent harness WP6 gate

Canonical pytest **1,145 passed / 15 Docker skips**; retained backend unittest
**75 passed / 15 Docker skips**; native **30**, websearch **18**, safety **5**,
redteam **7**, capability **18 passed / 6 Docker skips**. Total Python executions:
**1,298 passed / 36 skipped / 0 failed**, with **21 distinct unrun Docker cases**.
Frontend **36 passed / 0 skipped**, ESLint and production build passed (9 pages).
The established CI Python correctness lint, staged credential scan and diff
checks passed. No dependency installation or live provider call was required.

315 new offline Python cases cover verifier references/arguments (130), record
integrity and aggregation (78), actual worker integration (35), and structured
sandbox helper/worker behavior (72). Seven additional Docker cases are collected
but unrun here. Integration proves bounded repair, owned citation validation,
exact execution approvals, retained partial reports, replay without new effects,
different-model identity after fallback, fail precedence over truncated or stale
siblings, and rejection of deleted/tampered proof records. Two new frontend cases
cover assurance labels and fail-closed verified badges.

SQLite migration round trips and PostgreSQL SQL compilation passed in the
canonical suite. Live PostgreSQL, container image builds and isolation, provider
review quality, and real-model capability remain **PENDING OWNER RUN**. Structured
runner measurements are not proof against hostile in-process runtime tampering.
See `AGENT_VERIFICATION.md` and `SANDBOX_THREAT_MODEL.md` for the tested boundaries.

## Agent harness WP5 gate

Canonical pytest **830 passed / 8 Docker skips**; retained backend unittest
**75 passed / 8 Docker skips**; native **30**, websearch **18**, safety **5**,
redteam **7**, capability **18 passed / 6 Docker skips**. Total Python executions:
**983 passed / 22 skipped / 0 failed**, with **14 distinct unrun Docker cases**.
Frontend **34 passed**, ESLint and production build passed (9 generated pages).
The exact CI Python correctness lint, staged credential scan and diff checks
passed. `npm ci` remains the successful pre-flight install; no dependency changed.

163 new WP5 tests cover registry/policy (108), built-ins (43), tool catalog API
(8) and actual worker integration (4). They exercise all 16 combinations of risk,
taint and preapproval; owner policy replacement/revocation; stale/exact approvals;
schema/ref rejection; bounded transports; memory receipt recovery and quota races;
result validation, audit rollback, and notes-read permission enforcement.
Migration 0012 passes SQLite round trips and PostgreSQL SQL compilation.

The capability command was also attempted without the documented local Docker
skip flag and failed on the unavailable Docker cases; that is not an isolation
pass. The complete supported local gate above uses `MEDHA_SKIP_DOCKER_TESTS=1`.
Real Docker, live PostgreSQL/provider calls and real-model capability remain
**PENDING OWNER RUN**. Optional MCP and generic web transport are not enabled.

## Agent harness WP4 gate

Canonical pytest **667 passed / 8 Docker skips**; retained backend unittest
**75 passed / 8 Docker skips**; native **30**, websearch **18**, safety **5**,
redteam **7**, capability **18 passed / 6 Docker skips**. Total Python executions:
**820 passed / 22 skipped / 0 failed**, representing **14 distinct unrun Docker
cases**. Frontend **24 passed**, ESLint passed. The exact established CI Python
correctness lint, staged credential scan and diff whitespace checks passed.

162 new WP4 tests cover assembly (62), content storage (55), retrieval (26),
worker integration (10), and cache-hint/accounting contracts (9). The assembly
gate executes **1,000 seeded randomized successful cases with zero budget
overruns**. Integration includes compaction/replay, invalid summary retention,
budget exhaustion with partial work, retrieval taint and large-output fetching.
The existing workspace ownership test now checks empty per-owner NOTES.md
initialization rather than an absent scratchpad.

All four SQLite migration tests passed. PostgreSQL upgrade/downgrade SQL for
0010↔0011 compiled, but live PostgreSQL remains **PENDING OWNER RUN**. No live
model summary, cache hit, provider bill or Docker execution was measured.

## Agent harness WP3 gate

Canonical pytest **505 passed / 8 Docker skips**; retained backend unittest
**75 passed / 8 Docker skips**; native **30**, websearch **18**, safety **5**,
redteam **7**, capability **18 passed / 6 Docker skips**. Total Python executions:
**658 passed / 22 skipped / 0 failed**. The eight new Docker cases are discovered
twice, so these represent **14 distinct skipped Docker tests**, not 22 different
isolation checks. Frontend **24 passed**, ESLint passed. Python correctness lint,
Node helper syntax, diff whitespace and tracked credential scan passed.

153 new offline sandbox checks pass, including queue/owner/recovery cases,
filesystem and command boundaries, output/resource controls and deployment
separation. Real-container gates are **PENDING OWNER RUN**; their strict CI mode
fails if Docker/images are unavailable. The expected-negative strict-mode
collection check exited 2 locally, confirming it does not silently green skipped
isolation tests. Image builds and Compose execution were not run locally.

## Agent harness WP2 gate

Canonical pytest **352 passed** (95 agent tests: API 41, schema 6, queue 17,
worker 31). Other suites: backend **75**, native **30**, websearch **18**, safety
**5**, redteam **7**, capability **18 passed / 6 Docker skips**. Total Python:
**505 passed / 6 skipped / 0 failed**. Frontend **24 passed**, ESLint and production
build passed, including `/agent`. Python correctness lint and tracked credential
scan passed. Crash tests include stable action identity, interrupted non-idempotent
effects and atomic terminal finalization; controls interrupt blocked model/tool
awaitables. Real sandbox termination is the next work package's gate.

Browser interaction, a live provider, actual PostgreSQL and Docker execution were
not run locally. No existing native model/training boundary changed.

## Agent harness WP1 gate

Fresh pre-flight on main and the final WP1 run used the existing pinned
environment. WP1: canonical pytest **257 passed** (including **168 new gateway
tests**); retained backend **75**, native **30**, websearch **18**, safety **5**,
redteam **7**, capability **18 passed / 6 Docker skips**. Total Python:
**410 passed / 6 skipped / 0 failed**. Frontend: **4 passed**, ESLint passed;
Python correctness lint and tracked credential scan passed. `npm ci` passed at
pre-flight. All calls in tests use fakes/fixtures. Live provider smoke,
real-model evaluation and actual PostgreSQL execution: **PENDING OWNER RUN**.
These results do not supersede the narrower boundaries of each check below.

Validation recorded on 29 November 2026. Scope is the consolidated source tree, not a trained research model or production deployment.

## Local results

| Check | Result |
|---|---|
| Canonical workspace integration tests, including migrations | 89 passed |
| Retained backend/data-factory regression suite | 75 passed |
| Native model/tokenizer/pretraining suite | 30 passed |
| Web retrieval regressions | 18 passed |
| Safety policy tests | 5 passed |
| Red-team harness tests | 7 passed |
| Capability/evaluation tests | 18 passed; 6 container-dependent tests explicitly skipped |
| Math renderer compatibility and inherited-trust regressions | 4 passed |
| Python correctness lint (Ruff E4/E7/E9/F) | Passed |
| Frontend ESLint and production build | Passed; all six application pages generated |
| Python dependency advisory audit | No known vulnerabilities reported by pip-audit for pinned requirements |
| Production npm dependency advisory audit | No known vulnerabilities reported after the KaTeX update |
| Tracked credential-pattern scan | Passed |
| Running API + production Next HTTP integration | 12/12 checks passed |
| Data factory CLI startup | Passed |

Total: **246 passing tests and 6 explicit local skips**, across separate suites. The canonical suite also executes the reviewed Studio template's three application tests; user-edited code is never executed by the authoring API. Python 3.12, Node 24.22.3 and CPU PyTorch 2.15.0 were used locally.

The native training/resume demonstration uses a **39,520-parameter** model and tiny fixtures. Uninterrupted training and checkpoint-resumed training produce identical weights. This verifies mechanics only; it is not a meaningful 1B training run or capability evaluation.

## Migration and security evidence

- A frozen Medha 2.0 schema upgrades while preserving existing document text, PDF page references, conversations and usage counts.
- The initial migration creates only the original eight tables. Fresh install, downgrade/upgrade, downgrade-to-base and PostgreSQL/SQLite DDL compilation are checked.
- Owner isolation covers projects, source originals, passages, reports, computational runs and Studio revisions/exports.
- Regression checks cover revoked cookies, cross-site/oversized requests, file traversal/symlinks/hash mismatches, upload rollback/cleanup, explicit embedding consent, no-match retrieval, malformed provider data, project-memory isolation and stale generation cancellation.
- Model provenance comes from the checkpoint used during generation, not a mutable later lookup. Unsafe checkpoint pickle payloads are rejected.
- Source and computation exports retain exact snapshots and hashes; report abstention and the distinction between proposed/computed/physical work are tested.

## External gates

Docker is absent from the local executor. Python and JavaScript candidate-code runtime operations fail closed. Local tests explicitly skip actual container integration; GitHub CI pulls the pinned Python/Node images and runs those tests without the skip flag. Actual PostgreSQL migration, Compose validation and Docker image builds are also CI gates, not inferred from SQLite results.

No live external-model quality evaluation, meaningful native 1B training, GPU/cluster measurement, scientific solver integration, physical experiment, public deployment, security certification or backup-restoration drill occurred. No credentials or model weights were committed.

## Running application integration

A separate synthetic account/database was migrated with Alembic, then served by real Uvicorn and the production Next.js server. Twelve HTTP end-to-end checks passed: registration/project persistence; origin rejection; PDF/text original hashes; evidence/report/export/comparison; two-page reader and exact original bytes; approval gate and identical replay; Studio edits/revisions/restoration and all ZIP hashes; sanitized static preview response; model/audit status; seven cross-account access denials; six frontend route responses; revoked cookie rejection.

These were HTTP-level checks, not browser interaction tests. Rendered screenshots, click flows, mobile overflow and browser enforcement of the iframe sandbox remain unverified. The installed Chromium launcher had no browser binary, and automatic approval review rejected a browser download for the locally scoped QA task. No alternate download workaround was attempted after that rejection.
