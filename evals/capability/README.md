# Capability suite

The bank contains 210 original editable tasks. It is not a copy of a public benchmark. Category counts and checker names are validated by the test suite.

Run it against the configured local brain:

```powershell
python -m evals.capability --brain openai_compat --model <local-model-tag> --out reports/<local-model-tag>/
```

Set `MEDHA_BRAIN_BASE_URL` (for example an Ollama OpenAI-compatible endpoint), and keep the model server running. The model-specific `metrics.json`, `report.md`, 30-row `human_review.csv`, and cross-model `comparison.md` are written under `reports/`. A stub run only validates the harness and is not capability evidence.

For the public beta acceptance run, point `MEDHA_BRAIN_BASE_URL` to the same private, OpenAI-compatible endpoint used by the staged workspace and use a fresh output directory.

```sh
python -m evals.capability --release-gate --brain openai_compat --model "$MODEL_TAG" --out "$MODEL_REPORT_DIR"
```

The release command checks both pinned Docker workers before contacting the model. It returns 2 for blocked preflight and 1 when a measured run falls below [the category thresholds](bar.json), lacks a scored category, or encounters a provider or checker error. For a completed run, `metrics.json` and `report.md` retain the gate outcome. A pass covers the automated capability thresholds. The owner still reviews the human samples and verifies signed-in generation and capacity on the target host.

## What the automated checks establish

A native multi-turn conversation counts as failed if earlier turns fell out of the decoder context, even when the final text happens to match. The report counts how many turns lost context. The native control test uses intentionally constant output so a working gate must return a below-threshold score on the entire bank.

Instruction checks measure formatting and required words. Sentence boundaries use punctuation heuristics. HTML checks associate names with elements and their containers. CSS checks cover a limited set of explicit declarations and media queries. Equivalent markup outside that subset can fail. These tests cannot verify browser rendering, accessibility in a screen reader or the meaning of an answer. Review those separately. Scoring changes invalidate older report fingerprints, so compare both candidates again under the same revision.

## Compare two served models

Run both models with `--release-gate` at the same Git revision. For a baseline that requires provider sampling defaults, add `--provider-sampling-defaults` to both runs. This omits temperature and top-p during warmup and generation. The report records the request settings and a fingerprint of the tasks, prompt, and scoring code. Record the deployed model versions and actual provider defaults separately.

```sh
python -m evals.capability.compare reports/medha/metrics.json reports/claude/metrics.json
```

The offline comparator pairs tasks by ID and rejects fixture, mismatched, or unscorable runs. It prints the paired counts and a one-sided exact sign-test result. Exit 0 requires a candidate capability-gate pass, a statistically significant win at 0.05, and no observed category losses in aggregate. Exit 1 means these criteria were not met. Exit 2 means the inputs could not be compared. The result applies to this task bank. See the [full public launch plan](../../docs/PUBLIC_RELEASE.md) for held-out workflows and deployment gates.

The Python and JavaScript checkers require a local Linux Docker worker. Prepare the versioned images before running the suite:

```sh
docker pull python:3.11.18-slim-bookworm
docker pull node:24.22.3-bookworm-slim
```

Each execution has no network, no host mounts, a read-only filesystem, an unprivileged identity, CPU/process/time limits, and a 256 MiB memory-and-swap limit. Runtime image pulls are disabled. There is no fallback to host Python or Node if Docker, its daemon, or a prepared image is unavailable. Candidate payloads contain only inputs; expected answers stay in the parent evaluator. The Python Docker client's output is capped while it is read, and failed or timed-out containers are removed. The Python import filter and [`node:vm`](https://nodejs.org/download/release/v24.22.3/docs/api/vm.html) are defense in depth, not security boundaries. Docker resource controls are documented [here](https://docs.docker.com/engine/containers/resource_constraints/).

SQL operates on disposable in-memory fixtures with an authorizer and instruction budget; HTML and CSS are parsed as data by bounded helper processes. This remains a research harness, not a hardened multi-tenant execution service. Run its containers on a disposable worker without credentials or private data. Use `MEDHA_SKIP_DOCKER_TESTS=1` only for partial local fixture tests; CI runs both Python and JavaScript container integration tests without skips. The flag never changes execution behavior or enables a host fallback.

External JSONL tasks may be loaded with `load_public_jsonl(path, licence=...)`. The loader requires a licence note on every import; retain the dataset's source and licence terms with the local copy, and do not commit downloaded datasets unless their terms allow redistribution.
