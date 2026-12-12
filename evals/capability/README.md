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

The Python and JavaScript checkers require a local Linux Docker worker. Prepare the versioned images before running the suite:

```sh
docker pull python:3.11.18-slim-bookworm
docker pull node:24.22.3-bookworm-slim
```

Each execution has no network, no host mounts, a read-only filesystem, an unprivileged identity, CPU/process/time limits, and a 256 MiB memory-and-swap limit. Runtime image pulls are disabled. There is no fallback to host Python or Node if Docker, its daemon, or a prepared image is unavailable. Candidate payloads contain only inputs; expected answers stay in the parent evaluator. The Python Docker client's output is capped while it is read, and failed or timed-out containers are removed. The Python import filter and [`node:vm`](https://nodejs.org/download/release/v24.22.3/docs/api/vm.html) are defense in depth, not security boundaries. Docker resource controls are documented [here](https://docs.docker.com/engine/containers/resource_constraints/).

SQL operates on disposable in-memory fixtures with an authorizer and instruction budget; HTML and CSS are parsed as data by bounded helper processes. This remains a research harness, not a hardened multi-tenant execution service. Run its containers on a disposable worker without credentials or private data. Use `MEDHA_SKIP_DOCKER_TESTS=1` only for partial local fixture tests; CI runs both Python and JavaScript container integration tests without skips. The flag never changes execution behavior or enables a host fallback.

External JSONL tasks may be loaded with `load_public_jsonl(path, licence=...)`. The loader requires a licence note on every import; retain the dataset's source and licence terms with the local copy, and do not commit downloaded datasets unless their terms allow redistribution.
