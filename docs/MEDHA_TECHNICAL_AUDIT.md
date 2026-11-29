> Historical branch document. The unified entry point and current status are in [WORKSPACE_SETUP.md](WORKSPACE_SETUP.md) and [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md).

# Medha research integration and technical audit

Reviewed 2026-11-29. This is a development branch, not a release or a deployment.

## Repository state

- Base: `main` at `d8985294efb7`. Native 1B at `b843aefce013`; native 1T branch tip at `b56bccbb90f0` (14 ahead / 10 behind main). The model commits already include the January launch baseline. That baseline supplies the brain, safety modules and tests imported by the eval harness.
- The review branch integrates that shared baseline and the two native model presets. It preserves the current main README, the starter pack, the book acquisition kit, Data Factory source, and legacy frontend source files. Launch Medha OS serves `/` on this branch; the retained legacy frontend and stub chat are not the launch entry point.
- `medha-2.0` (`50758f912b92`) and the Studio and local-model PRs remain separate. The Phase 1 Medha 2.0 workspace has [green backend and frontend jobs](https://github.com/PatilPranav13-coder/Medha/actions/runs/46281492694). It has a different schema, API and frontend layout. Do not copy it over the launch app or combine database migrations without a migration plan.

## What is verified, and what is not

| Area | Evidence | Remaining blocker |
| --- | --- | --- |
| Native 1T | Dense decoder design, **1,001,103,584,256** unique parameters counted without allocation; topology arithmetic tests | No materialised full checkpoint, sharded initialisation, distributed optimiser, restart proof, throughput or quality data |
| Native 1B | **1,006,751,232** parameters; ByteBPE and local token-stream prep; tiny CPU fit, deterministic resume, export and local inference tests | No real 1B CUDA run. Capture VRAM, tokens/sec, validation loss, wall clock, checkpoint size, and resumed results |
| Checkpointing | Native 1B checks stream hashes and config before resume; tiny round-trip tests cover the CLI path | Validate CUDA/BF16 round-trip under pinned dependencies, then separately test rank recovery and atomic distributed checkpoint publication |
| Data | Existing Data Factory, starter pack and acquisition kit retained; backend suite and CLI help verified without downloads | Acquisition tools and catalogues are not rights approval or an approved corpus. Validate licence, attribution, revision, content hash, quality and near-duplicate leakage across pretrain/SFT/preference/eval splits before ingestion |
| Evaluation | 210 launch fixtures and 12 research/engineering prompts; reference-answer tests, not model performance | Independently reviewed sealed scientific tasks and reproducible baselines with matching tool/time/data access |
| Application | Launch runtime, auth, privacy, user-data and API tests passed locally; Medha 2.0 CI is separately green | No deployment or migration between products. Keep research-only data distinct from training inputs |
| CI and security | Older [CI](https://github.com/PatilPranav13-coder/Medha/actions/runs/46277447063) stopped on 11 JavaScript failures. A trusted startup probe reproduced Node 24.22.3 failing under 256 MiB virtual address space before executing evaluation code. Docker now caps memory plus swap at the same nominal 256 MiB, without allowing host Node fallback | Full container checks and image build must pass in GitHub Actions. Python subprocess filtering and Node VM are not independent security boundaries; no untrusted submissions on shared or credentialed hosts |

## Change and local checks

- `.github/workflows/ci.yml` preloads the versioned official Node image so the isolated worker can run without pulling at evaluation time.
- `evals/capability/sandbox.py` runs JavaScript in a disposable Docker container with no network or mounts, read-only root, non-root user, resource caps, timeout and cleanup. The candidate receives inputs, not reference answers.
- `evals/capability/test_capability.py` checks fail-closed behavior, command constraints, timeout cleanup, reference solutions, and synchronous/microtask timeouts. `evals/capability/README.md` documents the worker and what it does not protect.
- Local CPU results: backend 75, native model and tokenizer 22, search 18, safety 7, red-team 5, capability 16 passed (3 Docker-dependent tests skipped explicitly), totalling 143 passes. Ruff, tracked credential scan, Data Factory CLI help and whitespace checks passed. Docker, dependency audit and image build are CI checks, not local claims.

## Compute and next ten gates

1. Review this PR and require all CI checks, including the Docker-backed JavaScript fixtures.
2. Pin and record the runtime and device details for the reproducible 1B smoke run.
3. Approve a small, rights-cleared corpus and keep an untouched evaluation split.
4. Profile startup and memory with a bounded CUDA run once approved hardware exists.
5. Record a 1B checkpoint/restart pilot and its validation trajectory, not just one successful step.
6. Test a small sharded model for forward, gradient and optimiser equivalence.
7. Verify multi-rank checkpoint recovery and report throughput before any scaling decision.
8. Add sealed science benchmarks with independent rubrics and matched baseline settings.
9. Validate the 1T topology and measure memory/communication at small scale before proposing a funded run.
10. Integrate validated models into the research app only after capability and privacy gates pass.

The dense 1T design needs about 2.002 TB for BF16 weights alone, before activations and optimisation state. No GPU jobs, procurement, dataset downloads, new checkpoint publication, or production deployment were started by this audit. See [the 1T execution plan](MEDHA_1T_EXECUTION_PLAN.md) for the longer work breakdown.
