# Unified workspace validation

## App Factory review on 8 December 2026

A local SQLite comparison populated 24 runs with 256 KiB each of base files and generated files per run. A project list request took a median 66.22 ms before the column projection and 1.12 ms after, over 11 warm reads per version. The measurement covers that fixture and machine. A Git patch round-trip also recovered empty files, CRLF, Unicode line separators and a missing final newline.

The live task-manager planner trial used Qwen2.5-Coder-1.5B-Instruct Q4_K_M on four CPUs with schema-constrained decoding. The 180-second default expired during inference. With a 600-second assignment deadline the first response reached its 3,072-token output limit. The coordinator made one correction call and received a schema-valid plan. Two tasks claimed the same file, so the ownership check rejected it before dispatch. The two calls reported 1,064 input tokens and 3,747 output tokens in total. This trial verified bounded recovery, usage accounting and ownership enforcement. Successful end-to-end generation with this model remains open.

## App Factory web delivery

The App Factory task manager exercised registration, login, task creation, editing, deletion, due dates, priorities and its dashboard. The dashboard and database tasks overlapped, and the API task recovered on its second attempt. The project survived a coordinator restart. The science-club project selected web, QA and security roles. Both examples used recorded model responses and the production scheduler, integration and Docker build paths.

The task manager passed four generated application tests and the science-club site passed one. Both responded to a real HTTP startup probe. The Docker job passed 59 tests. The downloadable ZIP contains each project's source, runnable web build and evidence, including SHA-256 receipts. [Docker test results](https://github.com/PatilPranav13-coder/Medha/actions/runs/47382481546/job/145213966974) · [Download both examples](https://github.com/PatilPranav13-coder/Medha/actions/runs/47382481546/artifacts/15864421722)

Live CPU trials used the same task-management brief. The retained 63,648-parameter Medha checkpoint returned invalid planner JSON. The self-hosted Qwen2.5-Coder-7B trial reached the gateway's 180-second deadline. The 1.5B model reached its output limit on its first attempt and returned incorrectly typed task acceptance criteria on a revision. The production validator stopped the runs before specialist dispatch. A complete live model-generated application remains an open acceptance criterion.

## DC resistor questions on 9 December 2026

Two disposable signed-in apps answered the same 25 questions on CPU. Each question started a new Engineering conversation with web search off. Both apps had the same native checkpoint (`cd9429ab64271dc8aeb90575d3090d730f1a61772e0b7adfc405aed6c4d066ab`) and random seed. The candidate routed these questions to its DC resistor tool. The scorer reopened each saved answer and checked its stated value and unit against an independent numerical answer key.

| App | Correct value and unit | Answers saved |
| --- | ---: | ---: |
| Previous main, `bf38ec4`, native decoder | 0/25 | 25/25 |
| Engineering chat with the DC resistor calculator | 25/25 | 25/25 |

Accuracy increased by 100 percentage points on this panel. It covered all six ways to choose two known quantities, each of the two remaining unknowns at two operating points, and the original 12 Ω, 2 A question. For that question the old app returned 1.25 N/mm. The calculator returned 24 V. This experiment measures the application on single-resistor arithmetic. It provides no general language-model or research benchmark. [All prompts, reference values and saved responses](../evals/dc_resistor/comparison.json)

To reproduce with the same local weights, run from the candidate checkout and supply a separate checkout of the old main:

```sh
python -m scripts.bench_dc_chat --before /path/to/bf38ec4 --checkpoint /path/to/science.pt --out dc-results.json
```

## Research search quality on 5 December 2026

The primary panel covered machine learning, electronics, materials, physics, chemistry, space, computing and publication discovery. A disposable Free account submitted each question to a fresh Research conversation with web sources enabled, then reopened the saved answer and resolved every citation. The same questions and concept checks ran on the baseline and the release candidate. The local FastAPI app used SQLite, live public sources and extractive answers. [Question bank and scoring](../evals/research_search/README.md)

| Panel and run | Valid cited answers | Extracts supported by saved text | Expected concepts | Correct abstentions | Nonexistent / total references | Sequential p95 |
|---|---:|---:|---:|---:|---:|---:|
| Primary, baseline | 32/32 | 32/32 | 11/32 | 0/4 | 0/120 | 5.158 s |
| Primary, release candidate | 32/32 | 32/32 | 23/32 | 4/4 | 0/104 | 3.935 s |
| Separate panel, first exposure | 12/12 | 12/12 | 8/12 | 1/2 | 0/43 | 4.732 s |
| Separate panel, retest after correction | 12/12 | 12/12 | 7/12 | 2/2 | 0/40 | 3.385 s |

The first separate run produced an answer about an undocumented test rig using unrelated public results. The correction requires personal or unavailable observations to be supported by project evidence. The rerun abstained on that case and on a nonexistent exact publication title. One factual answer that previously passed the concept check missed it on the live rerun. Both separate-panel runs are preserved. [Case-level measurements and tested source versions](../evals/research_search/2026-12-05.json)

All four runs completed with zero request or protocol errors. Nine primary factual answers still missed their concept check, including strain gauges, grain strengthening and stable sorting. Exact source agreement and keyword coverage cannot establish scientific accuracy. Human review, staged concurrency and production-model quality remain open gates.

## Live Research chat on 4 December 2026

A disposable signed-in account used the canonical API, SQLite, live public providers and extractive Research mode with no model or API keys. Each request used Web sources set to Always. The check read each completed answer back from conversation history, resolved every bracketed citation within that saved turn and matched every returned sentence or publication title against its stored source.

| Public question | End-to-end time | Distinct cited records | Result |
|---|---:|---:|---|
| What is a thermocouple? | 6.76 s | 3 | Extracted sentences from public sources |
| How do reaction wheels control spacecraft attitude? | 3.34 s | 2 | Extracted sentences from public sources |
| Find research papers on perovskite solar cells. | 2.74 s | 5 | Crossref publication titles with DOI links |

All three answers contained valid citations. All ten cited records existed in the respective saved turns. All three answers passed the source-text check. An earlier run returned encyclopedia entries for the publication question. That finding led to a separate catalogue route and a regression test that requires publication records or an explicit abstention. These are single-client measurements on three questions. The representative quality evaluation, scientific correctness review and 50-user staging load gate remain pending.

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

## Chat gateway on 4 December 2026

A local Uvicorn process started with `MEDHA_REQUIRE_CHAT=true`, a temporary SQLite database and the existing 337,632-parameter native science checkpoint. A fresh Free account created a conversation, submitted an Ohm's law question over loopback HTTP and retrieved both persisted messages. The assistant message recorded the same checkpoint SHA-256 as the loaded model (`cd9429ab64271dc8aeb90575d3090d730f1a61772e0b7adfc405aed6c4d066ab`), 64 generated tokens and 311 ms of application-reported latency for that turn.

The question supplied 12 Ω and 2 A. The expected result is 24 V. A literal check for `24 V` or `24 volts` in the generated answer failed. This single sample measures the serving path and one answer check. The production model's research quality and throughput remain **PENDING OWNER RUN**. The local Ollama port refused the connection; the HTTP adapters were exercised with offline provider fixtures.

## Baseline on 29 November 2026

The following measurements cover the consolidated source tree at that date.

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

On 8 December 2026, the same eleven-turn conversation was sent to two disposable signed-in apps with an offline provider recording its inputs. On commit `75e6539`, 12 prior messages reached the provider on the final turn and the sensor serial from the first exchange was absent. With context budgeting, all 20 prior messages fit and the serial was present. Both databases retained all 22 messages. This measures the information supplied to inference. A real-model recall score requires the production checkpoint and capability run.

A separate synthetic account/database was migrated with Alembic, then served by real Uvicorn and the production Next.js server. Twelve HTTP end-to-end checks passed: registration/project persistence; origin rejection; PDF/text original hashes; evidence/report/export/comparison; two-page reader and exact original bytes; approval gate and identical replay; Studio edits/revisions/restoration and all ZIP hashes; sanitized static preview response; model/audit status; seven cross-account access denials; six frontend route responses; revoked cookie rejection.

These were HTTP-level checks, not browser interaction tests. Rendered screenshots, click flows, mobile overflow and browser enforcement of the iframe sandbox remain unverified. The installed Chromium launcher had no browser binary, and automatic approval review rejected a browser download for the locally scoped QA task. No alternate download workaround was attempted after that rejection.

## Scientific evidence regression panel

Run `python -m pytest backend/tests/test_evidence_integrity.py` from the repository root. This offline panel covers query consent, deletion during inference, provenance, malformed vectors, exact reader positions and project isolation. It also uses two synthetic sets to compare the search path with revision `5204cce`.

| Check | Original | Revised |
| --- | ---: | ---: |
| First result for a signed temperature, with both signs of each magnitude present | 17/50 | 50/50 |
| Quote the correct instrument reading while excluding an adjacent instrument with a similar ID | 0/25 | 25/25 |

The temperature set covers magnitudes 1 through 25, uses a Unicode minus sign in documents and an ASCII sign in queries, and fixes document order to break ties. The extraction set pairs each XR identifier with another that has a trailing zero. These are regression checks for specific failures. Real-world ranking, semantic model quality, and the research release gate require independent evaluation.
