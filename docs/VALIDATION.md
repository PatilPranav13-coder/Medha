# Unified workspace validation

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
