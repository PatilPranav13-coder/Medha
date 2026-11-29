# Capability suite

The bank contains 210 original editable tasks. It is not a copy of a public benchmark. Category counts and checker names are validated by the test suite.

Run it against the configured local brain:

```powershell
python -m evals.capability --brain openai_compat --model <local-model-tag> --out reports/<local-model-tag>/
```

Set `MEDHA_BRAIN_BASE_URL` (for example an Ollama OpenAI-compatible endpoint), and keep the model server running. The model-specific `metrics.json`, `report.md`, 30-row `human_review.csv`, and cross-model `comparison.md` are written under `reports/`. A stub run only validates the harness and is not capability evidence.

The JavaScript checker needs a local Linux Docker worker. Prepare its image before running the suite: `docker pull node:24.22.3-bookworm-slim`. Each run has no network, no host mounts, a read-only filesystem, an unprivileged identity, and a 256 MiB memory-and-swap limit. There is no fallback to plain host Node. The official Node runtime docs warn that [`node:vm` is not a security boundary](https://nodejs.org/download/release/v24.22.3/docs/api/vm.html); Docker resource controls are documented [here](https://docs.docker.com/engine/containers/resource_constraints/).

Python code runs in a local subprocess with an import filter and POSIX resource limits; the import filter is not OS isolation. SQL operates on disposable in-memory fixtures. This is a research harness, not a hardened multi-tenant execution service. Run model-generated code only in an isolated, disposable worker without credentials or private data. Use `MEDHA_SKIP_DOCKER_TESTS=1` only for partial local fixture tests; CI runs the JavaScript tests without skips.

External JSONL tasks may be loaded with `load_public_jsonl(path, licence=...)`. The loader requires a licence note on every import; retain the dataset's source and licence terms with the local copy, and do not commit downloaded datasets unless their terms allow redistribution.
