# Medha Coding Data Pool

**Canonical catalogue location:** `data-pools/coding/`

This pool supports code pretraining, coding instruction tuning, software engineering tasks, agent trajectories and defensive secure-coding training.

## Files

- [Medha_Coding_Data_Pool.xlsx](Medha_Coding_Data_Pool.xlsx) — human-readable catalogue workbook.
- [MEDHA_CODING_DATA_POOL_SPEC.md](MEDHA_CODING_DATA_POOL_SPEC.md) — acquisition architecture, quality gates, record schema, safety, scale metrics and Model Lab integration guidance.
- [SOURCES.json](SOURCES.json) — machine-readable registry intended for data-acquisition and training agents.

## Supported skill taxonomy

1. **Code generation:** natural-language requirements to compilable, tested implementations.
2. **Code understanding:** repository, file and function explanation grounded in source evidence.
3. **Debugging:** failing reproduction to root cause, minimal patch and regression tests.
4. **Testing:** specifications and code to unit, integration, boundary, property and fuzz tests.
5. **Repository engineering:** issue to repository map, plan, patch, build/test output and verified report.
6. **Agentic coding:** plan, permissioned tool call, real tool observation, bounded retry and independent verification.

Each record should be tagged by language, skill, difficulty, task type, provenance, source revision, rights status, test environment and actual execution result.

## Acquisition and storage

The catalogue lives in Git at `data-pools/coding/`. The linked upstream datasets and repositories remain owned/hosted by their respective providers. Do not commit bulk third-party code, books or full datasets into this repository.

The future Model Lab ingestion worker must:

1. Read `SOURCES.json` and select an approved source.
2. Resolve a pinned dataset revision or Git commit; do not ingest a moving branch without recording the resolved SHA.
3. Snapshot licence and attribution evidence at repository and file level where available.
4. Reject unknown, incompatible, non-commercial, share-alike or otherwise restricted rights for the intended training use unless separately approved by counsel/rights-holder.
5. Exclude private, leaked, deleted, secret-bearing, personal-data-bearing, opted-out and malware-bearing material.
6. Scan content, quarantine uncertain records, deduplicate exact and near duplicates, then normalize into the documented schema.
7. Execute permitted code examples and tests inside isolated, network-restricted sandboxes with CPU, memory, disk and time limits.
8. Split by repository/project/source family and time before creating immutable train/validation/test shards.
9. Write a data card, checksums and source manifest for every shard.
10. Publish only approved shards to the configured object store; training jobs must consume those immutable shard URIs and manifest versions.

## How other models and workers find the pool

From the repository root:

```text
data-pools/README.md
data-pools/coding/README.md
data-pools/coding/SOURCES.json
data-pools/coding/Medha_Coding_Data_Pool.xlsx
data-pools/coding/MEDHA_CODING_DATA_POOL_SPEC.md
docs/goals/CODING_MODEL_TRAINING_GOALS.md
```

Machine-readable discovery entry point:

```text
data-pools/coding/SOURCES.json
```

Canonical remote raw URL after merge to `main`:

```text
https://raw.githubusercontent.com/PatilPranav13-coder/Medha/main/data-pools/coding/SOURCES.json
```

Canonical browser URL after merge:

```text
https://github.com/PatilPranav13-coder/Medha/tree/main/data-pools/coding
```

Before merge, use the same paths with branch `feat/coding-data-pool` instead of `main`.

**Important:** a model that can read this catalogue can discover sources; it cannot infer that linked data is approved. It must consume only the immutable approved shard manifests from the configured data store.
