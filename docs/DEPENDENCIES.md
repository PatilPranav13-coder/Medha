# Dependency decisions

The web server uses the repository's existing FastAPI/Uvicorn dependencies. Search networking, model-compatible streaming, password hashing, and SQLite use the Python standard library. CPU model code uses the repository's existing PyTorch dependency.

| Package | Pin | Purpose | Trade-off |
|---|---|---|---|
| `sentry-sdk` | `2.77.0` | Optional exception reporting when `SENTRY_DSN` is set. PII capture, request bodies and local variables are disabled, and a scrubber removes credentials and query strings. | The owner must operate a Sentry project and review its retention/access settings. It is absent from the data path when the DSN is unset. The owner authorized this addition. |
| `python-multipart` | `0.0.34` | Parse bounded browser file uploads in FastAPI. | Multipart bodies are separately size-limited; keep the parser patched with deliberate pin updates. |
| `pypdf` | `7.2.0` | Extract text from user-uploaded PDFs without external executables. | PDF page and extracted-text limits bound input; scanned image-only PDFs have no OCR. |
| Ruff | `0.17.6` | CI static lint check for Python code. | Adds a pinned CI-only binary tool. |
| pip-audit | `2.10.1` | CI check for known vulnerabilities in the resolved Python requirements. | Requires a vulnerability database lookup during CI. |

Container image tags are pinned in the build files: Python `3.11.18-slim-bookworm`, Caddy `2.11.9`, and optional Ollama `0.40.18`. Review and update these tags deliberately when applying security updates.

Existing `requirements.txt` entries predate this launch work and are not newly introduced dependencies. CI tooling is pinned in the workflow: Ruff `0.17.6` and pip-audit `2.10.1`. Any future added package must be pinned to an exact version here and in the relevant requirements file, with its purpose and maintenance trade-off documented.

## Unified workspace dependency decision

The owner requested consolidation of the existing repository and attached checklist. This integrates the dependencies already used by `medha-2.0`, rather than introducing a second new stack. All direct backend and test dependencies are now pinned to the versions used for validation in `backend/requirements.txt` and `backend/requirements-dev.txt`. The frontend uses its committed npm lockfile.

| Package family | Existing purpose | Constraint |
|---|---|---|
| SQLAlchemy, Alembic, psycopg2-binary, pgvector | Canonical PostgreSQL/SQLite models, migrations and vector storage | Migrations must pass on both database engines; no extra database product is required. |
| httpx | Bounded model and scholarly-provider HTTP adapters | Tests use fixtures, optional private embedding requests require opt-in. |
| Pydantic/email-validator, pwdlib/Argon2, PyJWT | Typed inputs, password hashing and signed session tokens | Sessions are additionally tracked by token digest for server-side logout. |
| python-dotenv | Local-only configuration loading | Injected environment values take precedence; `.env` stays out of Git. |
| pytest | Existing canonical workspace integration suite | Test fixtures isolate database and original-file storage. |
| PyTorch | Existing native model research and optional serving | CPU CI uses 2.15.0; meaningful CUDA/1B training is a separate measured gate. |

The canonical API and frontend containers use the inherited pinned Python 3.11.18 and Node 24.22.3 image tags; optional Ollama uses the inherited 0.40.18 tag. No new paid service or scientific-solver dependency is introduced.

## Math renderer security update

The existing KaTeX dependency is pinned to **0.18.2**, including the copies used by `rehype-katex` and `micromark-extension-math` through an npm override. This is the first patched release for [GHSA-238p-pmpm-9mq7](https://github.com/KaTeX/KaTeX/security/advisories/GHSA-238p-pmpm-9mq7), where previously polluted prototype properties could enable trusted rendering. No new library is introduced. Node's built-in test runner checks ordinary inline/block rendering and that each consumer rejects inherited permission to load an external image. The override crosses the plugins' declared pre-1.0 range, so retain those compatibility tests when updating it. CI also audits production npm dependencies.

## Data Pool v1

Pool orchestration uses Linux file locks and the standard library for bounded HTTP, hashing, SQLite, snapshots and atomic writes. Product validation uses the existing pinned jsonschema. Native smoke preparation calls the repository Byte-BPE implementation. Docker is optional for development and required for executable promotion. Verification images use content digests in `datasets/data_pool_v1/config.json`. The operator preinstalls and allowlists them. No new runtime package, teacher or paid service is required.
