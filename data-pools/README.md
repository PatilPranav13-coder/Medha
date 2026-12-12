# Medha Model Data Pools

This directory is the canonical, version-controlled index for model-training data catalogues and their acquisition policies.

## Current pools

| Pool | Canonical location | Use |
|---|---|---|
| Coding | [coding/](coding/README.md) | Programming languages, code instruction, repository repair, agent trajectories and defensive secure coding |

## Consumption contract

Models and training workers must discover pools from this directory rather than from chat transcripts, personal downloads, hard-coded local paths or undocumented external links.

A pool catalogue is **not** a grant of training rights and is not itself a downloaded training corpus. Each acquisition must resolve an exact source revision and produce a source manifest recording the dataset/repository identifier, commit or dataset revision, file paths, licence evidence, attribution, access terms, source hash, acquisition time, exclusions and opt-out status.

Only immutable, rights-cleared and quality-approved shards under a controlled data store may be used for training. Keep raw source snapshots, quarantined records, approved shards and evaluation holdouts logically separate. Never train on an evaluation holdout.

## Storage convention

- Small, human-readable manifests and catalogues belong in this Git directory.
- Large raw data and prepared training shards belong in configured object storage or a dedicated data volume, not in Git.
- Every training run must record the pool-manifest commit, shard checksums, data-card version and preprocessing code revision.
- Training workers should use the pool manifest as their discovery entry point, then read approved data from the configured data-store URI.
