# Dependency decisions

The optional node_web@1 image reuses TypeScript 5.9.3 (Apache-2.0) for strict
client compilation. The registry URL and SHA-512 integrity in
`backend/app/factory/profiles/approved.json` must match the frontend lock.
The isolated supply stage verifies the archive before extraction and never
runs package scripts. The execution image has no npm, npx or registry
access. Python applications use the standard library and the existing Ruff
0.17.6 checker. See [worker setup](ENGINEERING_EXECUTION.md).

The web server uses the repository's existing FastAPI/Uvicorn dependencies. Search networking, model-compatible streaming, password hashing, and SQLite use the Python standard library. CPU model code uses the repository's existing PyTorch dependency.

| Package | Pin | Purpose | Trade-off |
|---|---|---|---|
| `sentry-sdk` | `2.77.0` | Optional exception reporting when `SENTRY_DSN` is set. PII capture, request bodies and local variables are disabled, and a scrubber removes credentials and query strings. | The owner must operate a Sentry project and review its retention/access settings. It is absent from the data path when the DSN is unset. The owner authorized this addition. |
| `python-multipart` | `0.0.34` | Parse bounded browser file uploads in FastAPI. | Multipart bodies are separately size-limited; keep the parser patched with deliberate pin updates. |
| `pypdf` | `7.2.0` | Extract text from user-uploaded PDFs without external executables. | PDF page and extracted-text limits bound input; scanned image-only PDFs have no OCR. |
| Ruff | `0.17.6` | CI static lint and reviewed Python checks in the isolated sandbox image. | Existing pinned binary, reused at image build time in WP6; no runtime installation. |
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

## Agent gateway

WP1 uses existing `httpx==0.29.0`, `sqlalchemy==2.1.9`, `alembic==1.20.1`,
`jsonschema==4.26.0`, and Python standard-library modules. No provider SDK or
tokenizer dependency is added. Provider transport tests use `httpx.MockTransport`;
live smoke checks are explicit owner operations. Token accounting falls back to a
documented conservative UTF-8 estimate when a tokenizer is not supplied.

WP4 reuses these dependencies for bounded context, owner-scoped content storage
and retrieval. No tokenizer package or external vector service is installed.
Optional provider prompt-cache hints use plain HTTP fields and conservative
accounting, with their official contract references in `PROVIDER_CONTRACTS.md`.

WP5 uses the existing pinned `jsonschema` validator and `httpx` for fixed scholarly
provider requests. No new package is introduced. MCP remains a documented adapter
seam, with no installed SDK or live transport. Tool JSON Schemas cannot resolve
remote references.

## Agent sandbox runtime

No new package family is added. Candidate images retain the existing
version pins `python:3.11.18-slim-bookworm` and `node:24.22.3-bookworm-slim`. The local
built image names are `medha-sandbox-python:3.11.18-v2` and
`medha-sandbox-node:24.22.3-v2`. Approved computational packages in these images
are Python's standard-library `math`, `statistics`, `decimal`, `fractions`, `csv`
and `unittest`; Node uses its built-in APIs and test runner. NumPy/SciPy/Pandas and
specialist solvers are not silently added. Their future addition needs the owner's
dependency approval and a rebuilt reviewed image. Runtime installers are removed.

WP6 reuses the already approved `ruff==0.17.6` binary inside the Python image,
installed only at image build time before pip/ensurepip removal. Its fixed review
invocation ignores candidate configuration and noqa suppressions, selects
`E4,E7,E9,F`, and never applies fixes. This extends the existing CI dependency's
execution location; it adds no new dependency or runtime installation path.
The Node image adds only a read-only helper using built-in `node:test` structured
events and `node --check`; syntax checking remains **inconclusive for full lint**.

The repository already requires Docker for isolated candidate evaluation. The
new separate sandbox-worker image pins that existing runtime's CLI to
`docker:29.10.1-cli`, a tag checked against the
[official image catalogue](https://hub.docker.com/_/docker) and
[Docker 29 release notes](https://docs.docker.com/engine/release-notes/29/)
on 29 November 2026. The API image does not contain that client or receive its
socket. Tags are version-pinned but remain registry-mutable; production operators
should resolve and review digests before building. No image pull or package
installation happens during a job. Builds and actual Docker gates remain separate
CI/owner operations when Docker is absent locally.

### Locked worker releases and development audit

- The PDF worker reuses pypdf 7.2.0 from backend/requirements.txt. Its pure
  Python wheel and SHA-256 are pinned in the operator catalogue. No optional
  crypto, image codecs or build backends are installed. The license is copied
  into the image. The base Python and Node image digests and applicable Ruff
  0.17.6 wheel hashes are fixed in the sandbox image recipes.
- The frontend development lock upgrades cross-spawn to 7.1.2, the TypeScript
  ESLint family to 8.75.0 and its nested minimatch to 11.0.12 to clear the
  development audit. The approved indirect development-only package
  @isaacs/nonrecursive-glob-match 1.1.0 supplies minimatch's nonrecursive glob
  matcher. Its integrity is pinned in frontend/package-lock.json and it does
  not become part of the candidate runtime.


## TypeScript server verification

The node_server@1 build stage reuses Node.js 24.22.3 and the frontend's reviewed TypeScript 5.9.3, @types/node 22.20.5 and undici-types 6.21.0 integrity pins. TypeScript checks application code, the Node declarations check its built-in modules, and undici-types supplies the transitive HTTP definitions. npm ci runs only during image construction against the checked-in lock with lifecycle scripts disabled. No candidate files enter that stage.

The owner approved Chromium for the isolated browser check. Dockerfile.node_web pins the Node build image and Microsoft's Playwright v1.66.0 Noble image by SHA-256. The latter supplies the Chromium headless shell and its runtime libraries. The observer speaks to that executable over a private pipe using only Node built-ins. There is no new production application package. Changing the toolchain requires reviewing its lock and image digests, rebuilding, rerunning the Docker tests and pinning the resulting image ID on the worker.

## Editable documents and PDF export

The owner approved pinned free document libraries and their required packages. The server builds files from bounded plain text and library-supplied templates. It never opens a submitted Office template, loads a remote font or executes a document macro. Review these packages during security updates, especially native wheels and the bundled PDF font.

| Package | Pin | Use |
|---|---|---|
| python-docx | 1.2.0 | Editable Word headings, paragraphs and bullet lists |
| python-pptx | 1.0.2 | Editable PowerPoint slides and text boxes |
| reportlab | 5.1.3 | In-memory paginated PDF with embedded Vera font subsets |
| pillow | 13.0.0 | Image dependency of python-pptx and ReportLab |
| lxml | 6.2.1 | Office Open XML serialization for both Office writers |
| XlsxWriter | 3.3.6 | python-pptx package requirement for Office workbook handling |
| charset-normalizer | 3.5.3 | ReportLab text-encoding dependency |

The optional image classifier and continued adapter use the existing CPU PyTorch 2.15.0 installation. The operator retrieves the public, digest-pinned [ResNet-18 weights](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) and ImageNet labels separately. Verify acceptable use for the intended deployment. No model or training image is included in Git. Browser media decoding and recording use platform APIs.

## Local foundation profiles

The comparison reuses the existing Ollama 0.40.18 runtime and Python standard library. The Linux amd64 release archive is SHA-256 pinned in the workflow. The [model registry](../backend/app/core/foundation.py) pins the Qwen3 4B Instruct 2507 and Qwen2.5 7B Instruct Ollama manifests. The weights remain on the inference host and inherit their model licenses. The 4-bit quantization reduces CPU memory needs but can change output quality. A tag update requires an explicit review and remeasurement. [Model cards and setup](FOUNDATION.md)

## Frontend version parsing

For [GHSA-rfgr-cjwv-66j6](https://github.com/advisories/GHSA-rfgr-cjwv-66j6), pin the existing semver copies to 7.8.6 under sharp and is-bun-module, and 6.3.2 for development tools that require 6.x. These patches address excessive work parsing version ranges, stay within the consumers' declared ranges and introduce no new packages. Check both the production and full lockfile with npm audit.
