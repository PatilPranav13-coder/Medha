# Run the unified Medha workspace

The supported application is `backend/app/main.py` plus `frontend/src/`. Root HTML files, `backend/main.py`, and the character-level demo are retained historical implementations and are not the default deployment. Native model code and the data factory remain independent, testable packages.

## Quick local start (no model, GPU, Docker or API key required)

Use Python 3.11+ and Node 24. From the repository root:

```sh
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r backend/requirements-dev.txt
python scripts/init_workspace.py
python -m alembic -c backend/alembic.ini upgrade head
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

In a second terminal:

```sh
cd frontend
npm ci
npm run dev
```

Open <http://localhost:3000>, create an account, and create a project. `init_workspace.py` creates a private `.env` with a random secret, SQLite development database and native model placeholder; it never replaces an existing `.env`. Use `localhost` consistently for the frontend and API so same-site session cookies work.

Available pages:

| Page | Workflow |
|---|---|
| `/` | Projects, files, project instructions, memory and model-backed conversations |
| `/papers` | Scholarly discovery, saved collections/searches, private originals, evidence comparison, hybrid search and extractive reports |
| `/papers/reader` | Authenticated original document, exact PDF page and text preview with provenance |
| `/lab` | Review a hypothesis/protocol, approve frozen inputs, run a registered calculation, inspect checks, replay and compare |
| `/studio` | Create a complete experiment-tracker template, edit and version files, inspect a restricted static preview, export source |
| `/models` | Inspect configured model, capability boundaries and account activity |

No LLM is needed for source organization, extractive reports, calculations or template generation. Searching scholarly APIs requires internet access. Full-text papers are uploaded by the user; metadata discovery is not an unrestricted paper downloader. Original uploads are stored privately outside Git. Optional semantic indexing and query embeddings require a configured embedding provider and explicit opt-in; lexical retrieval remains available without one.

## Enable chat

### Your native Medha model

Install the optional `medha_local_llm/requirements.txt` into your environment, then set:

```dotenv
MEDHA_AI_PROVIDER=native
MEDHA_MODEL_NAME=medha-native
MEDHA_NATIVE_CHECKPOINT=/absolute/path/to/your/medha.pt
MEDHA_NATIVE_DEVICE=cpu
MEDHA_NATIVE_MAX_TOKENS=128
```

Use a version-compatible checkpoint exported by the native training pipeline. The serving loader uses tensor/primitive-only checkpoint loading. Native generation is serialized and returns one completed chunk. `/models` can verify that the checkpoint loads, but does not certify its scientific or coding quality. No useful trained checkpoint is supplied in Git. Tiny CPU fixtures verify the mechanics, not a trained 1B capability.

### Temporary comparison providers

For a new local chat installation, [select a pinned foundation profile](FOUNDATION.md) before initializing the environment. Its setup command replaces the initialization step above. Existing environments remain intact.

Ollama: set `MEDHA_AI_PROVIDER=ollama`, `MEDHA_AI_BASE_URL=http://localhost:11434`, and a model you have already installed in `MEDHA_MODEL_NAME`/`MEDHA_MODELS`.

For a compatible HTTP provider, set `MEDHA_AI_PROVIDER=openai-compatible`, an operator-chosen `MEDHA_AI_BASE_URL` and the installed model ID. Supply `MEDHA_AI_API_KEY` when the server requires bearer authentication. Chat sends the conversation and selected project context to that server.

### Chat readiness

For a chat deployment set `MEDHA_REQUIRE_CHAT=true` and `MEDHA_MODEL_NAME` to the installed model. If you set the `MEDHA_MODELS` allowlist, its first entry is the default. At startup the API warms that model with one fixed four-token-budget request. Native deployments load and validate the configured checkpoint. Startup fails if the required model cannot warm. The default model-free deployment can start with empty model settings.

```sh
curl --fail-with-body http://127.0.0.1:8000/readyz
```

For example, `{"status":"ready","database":"ready","chat":"registered"}` means the database responded and the configured default model appears in the provider registry. The native equivalent reports `loaded`. On a dependency failure the endpoint returns 503. A missing model reports `model_missing`; an unreachable or unauthorized registry reports `provider_unavailable`. A database failure skips the model check. The API shares one registry lookup across probes for five seconds and sets a three-second total deadline. Probes use the configured server and send no conversation data. Ollama exposes its registry at `/api/tags` and compatible servers at `/v1/models`. [Ollama model registry](https://docs.ollama.com/api/tags)

Compose uses this probe when chat is required. For model-free research it uses `/health/ready`, which checks the database. Use `/healthz` for process liveness. Run the signed-in chat and performance gates separately to verify generation under load and model quality. [Acceptance and operator measurements](V1_INTEGRATION.md)

## Docker with PostgreSQL/pgvector

Copy `.env.example` to `.env`, replace the authentication secret and database password, and run:

```sh
docker compose up --build -d
```

The Compose stack binds API and frontend to loopback, applies Alembic migrations, and retains PostgreSQL, original documents and optional Ollama model files in named volumes. It does not download model weights. If using Ollama, separately install your chosen model in that service. `MEDHA_INSTALL_NATIVE=true` includes CPU PyTorch in the API image; mount a private checkpoint read-only through a local Compose override. GPU serving needs an operator-managed CUDA runtime and hardware.

Do not reuse a launch-branch SQLite database: that schema is different. The canonical schema is the `backend/alembic` lineage. The frozen initial PostgreSQL vector column is 768 dimensions: changing `MEDHA_EMBEDDING_DIMENSION` requires an explicit column/data migration and re-indexing, not just a configuration edit. Existing Medha 2.0 databases upgrade in place; existing users sign in again because sessions now have server-side revocation. The older launch database must be backed up/exported and migrated deliberately; no destructive automatic conversion is attempted.

## Verification

To use Research chat, create a conversation in Research mode. Upload a project document for private Q&A or select Auto or Always under Web sources. Off is the default. New answers have clickable numbered citations. A missing source leads to an abstention. Choosing public search sends the current question or publication topic to configured providers.

The general search chain can use Brave (`BRAVE_API_KEY`) or SearXNG (`MEDHA_SEARXNG_URL`) and falls back to Wikipedia. `MEDHA_SEARCH_PROVIDER` selects the preferred provider. Bibliography requests search the Papers catalogue and arXiv. Enable the optional model synthesis setting only after assessing its cited answers. Check a public search manually with `python -m websearch "What is a thermocouple?"`.

```sh
python -m pytest backend/tests
python -m unittest discover -s backend -p 'test_*.py'
python -m unittest discover -s medha_local_llm/tests
python -m unittest discover -s websearch -p 'test_*.py'
python -m unittest discover -s safety -p 'test_*.py'
python -m unittest discover -s evals/redteam -p 'test_*.py'
python -m unittest discover -s evals/capability -p 'test_*.py'
cd frontend
npm test
npm run lint
npm run build
npm audit --omit=dev --audit-level=low
```

Model tests require PyTorch. Candidate-code evaluation requires Docker with the pinned Python and Node images already present. Runtime execution fails closed if Docker or an image is missing; there is no unsafe host fallback. `MEDHA_SKIP_DOCKER_TESTS=1` explicitly skips container integration tests only on machines without Docker. CI does not set that flag and must pass the actual container tests.

The computational notebook runs reviewed bounded functions with validated numeric inputs. It cannot execute user Python, generated code, arbitrary expressions or downloaded dependencies in the API. It is distinct from the isolated candidate evaluator.

## Operations and remaining deployment gates

The stack is local/single-region software, not a globally hosted service. Before a public release, configure HTTPS, `MEDHA_ENV=production`, `MEDHA_COOKIE_SECURE=true`, exact CORS origins and `MEDHA_REGISTRATION_ENABLED=false` if registration is closed. Put a shared rate limiter in front of multiple API replicas; the built-in limiter is single-process. Provision storage quotas, monitoring, a secret manager and independent review. No cloud resources are created by these files.

Back up the database **and** the original-document volume together while writes are quiesced. Use PostgreSQL's native dump/restore tools for PostgreSQL; `scripts/backup.py` is only for SQLite. Keep backups encrypted outside the host and test restoration into a new isolated deployment before considering recovery validated. The historical `docs/archive/render-demo.yaml` free-demo blueprint has no durable original-file volume and is not a production recipe.

There is no automated S3 storage, Redis queue, institutional SSO, password reset/email verification, distributed model runtime, scheduled backups or production monitoring in this milestone. Their status is explicit in the implementation matrix.
