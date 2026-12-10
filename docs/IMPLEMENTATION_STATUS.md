# Medha implementation and remaining work

This matrix reconciles the README and the supplied master development checklist with the unified implementation. “Implemented” means software exists with tests for its stated boundary. It never means trained intelligence, domain certification, physical execution or production operations have been demonstrated.

## Branch consolidation

The consolidation preserves `main`'s data factory and rights-aware acquisition kits, `integration/medha-research-stability`'s native model/evaluation work (PR #6), and `medha-2.0`'s Next.js/FastAPI research workspace (including PR #4). The canonical application is `backend/app` plus `frontend/src`. Its database follows Alembic; the independent old launch application and SQL migrations are historical. Do not point the new app at an old launch database.

## Master-checklist status

The [v1 integration map](V1_INTEGRATION.md) traces each of the 15 release requirements to the running app, the remaining changes and the evidence needed for acceptance.

| Checklist phase | Implemented scope | Remaining acceptance gates |
|---|---|---|
| 0 — Foundation | Consolidated application/model/data/evaluation code; pinned Python dependencies; frontend lockfile; local initialization; Docker configuration; backend/frontend/migration/evaluation CI | Branch protection and release policy; separately operated dev/staging/production; deliberate legacy data migration |
| 1 — Core platform | Public Free accounts and versioned signup consent; lab and enterprise invitation-only membership; Argon2 hashes, HTTP-only signed and revocable sessions; owner-scoped projects/documents/conversations/memory; PostgreSQL/SQLite; Alembic; original private files; metadata-only audit events; bounded requests; model selection and usage/latency recording | Shared workspace content and billing, account recovery, object storage backend, Redis/background work, shared quotas/rate limits, automated operational backups and monitoring |
| 2 — Research Lab | Crossref/optional OpenAlex/Semantic Scholar metadata; bibliographic collections and RIS; saved searches; PDF/text parsing; page-aware passages; retained authenticated originals; source/rights metadata and SHA-256; BM25 + compatible embeddings with reciprocal-rank fusion; extractive comparison/reports with source snapshots and explicit no-evidence abstention | Licensed full-text acquisition, OCR/layout/equation/table extraction, author graphs, learned reranking, contradiction/scientific synthesis evaluation, human-reviewed literature quality benchmark |
| 3 — Research agent | Bounded persisted review→compute→check→record workflow; user-authored hypotheses, protocols, variables and assumptions; approval of immutable input hash; atomic execution claim; failure records; replay and result comparison | Autonomous planning, dynamic dependency scheduling, hypothesis generation, tool-policy reasoning, background cancellation/recovery, iterative research-quality benchmark |
| 4 — Computational Lab | CSV descriptive statistics/approximate uncertainty; least-squares regression; ideal Brayton parameter sweep; RK4 exponential decay versus analytic reference; finite/range/resource bounds; tool/version/source hash; exact input/result snapshots and exports; separate container-isolated Python/JS candidate evaluation | General isolated notebook worker service, NumPy/SciPy/Pandas/Jupyter integration, arbitrary-code queues, optimization/Monte Carlo, validated OpenFOAM/SU2/OpenMDAO/FEA/QuTiP connectors |
| 5 — Engineering Lab | Ideal Brayton efficiency calculation with ideal-gas assumptions and units; analytical/numerical reference checks for supported tools | Validated aircraft sizing/aerodynamics/structures; real engine cycle/component/thrust models; semiconductor/RTL/EDA; materials database; quantum, robotics and other specialist workflows; independent expert review |
| 6 — Studio | Complete fixed experiment-tracker application template; requirements capture; inspectable multi-file source; editing/version history; restricted static preview; source ZIP with manifest, tests and deployment files | General natural-language software generation; controlled terminal/build workers and live backend preview; autonomous repair; Git/deploy integrations; native mobile/desktop generation |
| 7 — Model Lab | Native Transformer and byte BPE; rights-aware preparation; held-out overlap protection; tiny deterministic training/resume tests; safe checkpoints; corrected top-p sampling; 1B training architecture; 1T parameter/topology estimates; optional native serving adapter | Approved useful corpus; actual CUDA 1B smoke run/throughput/memory/recovery; meaningful 1B pretraining/SFT/evaluations; model experiment dashboard/cards; FSDP/tensor/pipeline parallelism; any measured 1T training |
| 8 — Knowledge/memory | Project documents, exact retained originals, source URLs/rights labels, page passages, embeddings tagged by model, file/passage/result hashes, memories, comparison and report history | Global versioned source registry, concept/knowledge graph, source revision conflict detection, full scientific-document parsing |
| 9 — Infrastructure | Local non-root Docker services, persistent volumes, database migrations, live/ready health endpoints, cookie/origin protections and CI | Hosted service, managed PostgreSQL/S3, GPU inference service, TLS/secret operations, tested backup restoration, distributed limits, load testing, regions/data residency, incident response drill and independent security assessment |
| 10 — R&D pilots | Testable synthetic workflows and reviewable artifacts for a narrow research loop | Real expert-reviewed literature/research projects, aircraft/chip/materials/quantum demonstrations, external research teams, measured benefits, reliable institutional onboarding |

## Coding-model training goal and canonical data pool

The coding model's canonical data-pool catalogue is maintained at `data-pools/coding/`:

- `data-pools/coding/Medha_Coding_Data_Pool.xlsx` — source catalogue workbook.
- `data-pools/coding/MEDHA_CODING_DATA_POOL_SPEC.md` — acquisition, rights, quality and pipeline specification.
- `data-pools/coding/SOURCES.json` — machine-readable discovery registry for models and workers.
- `data-pools/coding/README.md` — consumption instructions.
- `docs/goals/CODING_MODEL_TRAINING_GOALS.md` — detailed coding-model goals.

Remote machine-readable discovery URL after merge to main:
`https://raw.githubusercontent.com/PatilPranav13-coder/Medha/main/data-pools/coding/SOURCES.json`

Other models must discover the pool from these repository paths rather than undocumented local paths or chat context. They must not automatically train on every linked source. Source links are catalogues, not downloaded datasets or permission grants. Large raw sources, quarantine and approved training shards must live in configured object storage/data volumes, outside Git. Configure `MEDHA_DATA_POOL_STORAGE_URI`, `MEDHA_DATA_POOL_RAW_URI`, `MEDHA_DATA_POOL_APPROVED_URI` and `MEDHA_DATA_POOL_HOLDOUT_URI`; these are configuration requirements until provisioned. Training workers must consume immutable approved manifests only, with checksums, licence evidence, source revisions and data-card versions recorded for every checkpoint.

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
- A tiny random-initialized checkpoint verifies inference/training mechanics. It does not establish 1B model quality, research ability, coding competitiveness or scientific expertise.
- Model API tests use fixtures except the tiny native checkpoint round trip. No external inference credential, GPU training job, paid service, solver license, real laboratory or public deployment is assumed.
- Docker-dependent execution and PostgreSQL checks are separate CI gates. Local environments lacking those services must report skips rather than claim a successful container/production demonstration.

## Next work in dependency order

1. Maintain the consolidated CI gates; establish a deliberate release policy and branch protection.
2. Complete a human-reviewed literature demonstration with reference answers and citation-quality measurements.
3. Add an isolated queued scientific worker with approved dependencies, cancellation and recovery; preserve the existing fail-closed rule.
4. Build an approved scientific corpus and measure actual 1B CUDA training/recovery on budgeted hardware.
5. Evaluate native capability against held-out science/coding/tool benchmarks before promoting it in the model gateway.
6. Select one solver/domain and validate it against trusted reference cases before expanding disciplines.
7. Harden one production region, restore backups and pilot with real researchers before global expansion or 1T scale.
