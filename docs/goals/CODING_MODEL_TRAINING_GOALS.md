# Medha Coding Model — Goals and Acceptance Criteria

## Canonical data-pool location

The canonical, version-controlled data-pool catalogue is kept in this repository at:

- `data-pools/coding/Medha_Coding_Data_Pool.xlsx` — human-readable source catalogue.
- `data-pools/coding/MEDHA_CODING_DATA_POOL_SPEC.md` — ingestion, quality, rights and training architecture.
- `data-pools/coding/SOURCES.json` — machine-readable source registry and discovery entry point.
- `data-pools/coding/README.md` — instructions for developers, models and acquisition workers.

The remote source registry, once this branch is merged into `main`, is:

`https://raw.githubusercontent.com/PatilPranav13-coder/Medha/main/data-pools/coding/SOURCES.json`

The browsable directory is:

`https://github.com/PatilPranav13-coder/Medha/tree/main/data-pools/coding`

Other models and workers must read `SOURCES.json` as the discovery contract. They must not assume that linked content is licensed for training. Large raw datasets and approved training shards are **not** stored in Git; they belong in configured object storage/data volumes. The exact store URI, manifest version and checksums must be recorded per run. Configure `MEDHA_DATA_POOL_STORAGE_URI`, `MEDHA_DATA_POOL_RAW_URI`, `MEDHA_DATA_POOL_APPROVED_URI` and `MEDHA_DATA_POOL_HOLDOUT_URI` for the deployment. Until those values point to real provisioned stores, the URIs are configuration requirements, not existing storage locations.

## Mission

Train and evaluate Medha's own coding model so it can generate, understand, debug, test and engineer software repositories, use tools safely, and verify its outputs with actual execution evidence.

## Skills to master

1. **Code generation:** convert natural-language specifications into complete, idiomatic, compilable implementations with constraints and tests.
2. **Code understanding:** explain files, functions, call paths, dependencies, data flow, APIs and architecture using repository evidence.
3. **Debugging:** reproduce failures, isolate root causes, make minimal patches and demonstrate regression tests.
4. **Testing:** produce unit, integration, boundary, property-based and fuzz tests; interpret real test outputs.
5. **Repository engineering:** navigate multi-file codebases, inspect issues, plan changes, modify code, build, test, review and report.
6. **Agentic coding:** decompose tasks, request permissioned tools, observe actual tool results, handle failures, retry within limits and independently verify completion.
7. **Defensive cybersecurity:** recognise common weaknesses, apply secure defaults, write defensive tests, explain mitigations and perform authorised code review. Do not train operational compromise, credential theft, malware deployment or unauthorised exploitation.

## Language and format coverage

Initial targets include C, C++, C#, Python, Rust, Java, JavaScript, TypeScript, Go, Ruby, PHP, Swift, Kotlin, Scala, R, Julia, Lua, Perl, Haskell, OCaml, Elixir, Erlang, Clojure, F#, Dart, Objective-C, Bash, PowerShell, SQL, HTML, CSS, Solidity, x86/ARM assembly, CUDA, Fortran, COBOL, Verilog, SystemVerilog, VHDL, Groovy, MATLAB/Octave, Protocol Buffers, HCL/Terraform, YAML, JSON and TOML.

Coverage must be measured using actual rights-cleared tokens, unique projects and verified tasks for each language. Do not claim equal competence across languages based only on a language appearing in the corpus.

## Required data record

Every training record must preserve a stable ID, record kind, language, skill, difficulty, prompt, source/target or patch, tests, real execution output, repository and commit identity, file path, dataset revision, licence evidence, content checksum, privacy/secret scans, opt-out state, split and quality decision. See `data-pools/coding/MEDHA_CODING_DATA_POOL_SPEC.md` and `SOURCES.json`.

## Model Lab requirements

- Discover source catalogues from `data-pools/README.md` and `data-pools/coding/SOURCES.json`.
- Resolve and pin dataset revisions and repository commits.
- Preserve repository-level and file-level licensing evidence and attribution.
- Exclude unknown/incompatible rights, private or leaked code, secrets, personal data, opted-out sources and unsafe content.
- Keep non-commercial/share-alike materials segregated unless the intended use is explicitly cleared.
- Run exact and near-deduplication across repositories, datasets and time snapshots.
- Validate code in isolated containers; record compiler/runtime versions, commands, exit codes, resource usage and test results.
- Keep training, validation, test and benchmark holdouts separated by repository/project/source family to prevent leakage.
- Publish immutable approved shards and data cards with checksums.
- Train only from approved manifests; record data-manifest commit, shard hashes, preprocessing version, tokenizer and training configuration in every checkpoint.
- Respect removal, takedown and opt-out requests by tracing source lineage to affected shards and checkpoints.

## Acceptance criteria

The coding model is not accepted based on token volume or source row count. It must demonstrate:

- Reproducible pretraining and fine-tuning.
- Build/test success on held-out coding exercises.
- Correctness and instruction-following evaluation.
- Repository issue resolution with applicable tests.
- Debugging and patch quality evaluated independently.
- Agent task completion with actual tool observations.
- Defensive vulnerability detection and remediation on approved test suites.
- No material contamination of benchmark holdouts.
- Per-language coverage and performance reports.
- Data rights, provenance and removal audits.

## Scale ambition

The aspiration of one trillion programs per language is recorded as a long-term ambition, not a feasible ingestion quota. Raw program counts are ambiguous and encourage duplication. Scale by verified rights-cleared tokens, unique repositories, distinct tasks, test pass rates, source diversity and measured benchmark improvements. Increase compute and storage only when the corpus and evaluation evidence justify it.
