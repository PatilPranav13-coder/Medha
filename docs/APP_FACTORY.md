# Nivaru App Developer

The existing /factory URL and API names remain stable. See [Node.js servers and browser verification](APP_DEVELOPER.md) for the additional runtime.

For the optional TypeScript client and Python API runtime, see the [build guide and acceptance gates](ENGINEERING_EXECUTION.md#wp1-operator-guide). The portable web path below still applies to Python-only projects.

## Architecture assessment

The canonical workspace uses the Next.js App Router and a cookie-authenticated FastAPI server. PostgreSQL stores accounts, private projects, conversations, memories and research records. SQLite supports local development and offline tests. Alembic manages database changes. The existing Studio produces a fixed scaffold. The agent harness adds operator-controlled model profiles, usage accounting, tool grants, evidence records and a Docker sandbox. Its runs each have one agent. The missing layer is coordination of multiple specialists over the same product requirements.

The factory extends this architecture with a persisted project run, a dependency graph, isolated task outputs and integration checks. The public API authorizes every request against the existing project owner. A coordinator handles planning and specialist calls. A separate build worker verifies integrated files. The browser displays only stored outputs, events and build evidence. These responsibilities are split between `backend/app/factory` and the `/factory` workspace in Next.js.

## Running the factory

1. Configure the existing Nivaru database, authentication secret and frontend origin as described in [workspace setup](WORKSPACE_SETUP.md). Use a separate deployment for development inference. Apply the migrations with `python -m alembic -c backend/alembic.ini upgrade head`.
2. Give the gateway an enabled model profile authorized for this user. For vLLM or Ollama's OpenAI-compatible interface, use the actual service URL and installed model name. Set its real context and output limits. Seed the private profile configuration with `PYTHONPATH=backend python -m app.gateway.seed --config /path/to/profiles.json`. The gateway guide covers user allowances, profile fields and secret handling. [Model gateway](MODEL_GATEWAY.md)
3. Set `MEDHA_AGENT_ENABLED=true`, positive `MEDHA_AGENT_DAILY_TOKENS` and `MEDHA_AGENT_GLOBAL_DAILY_TOKENS` according to the available model capacity. For automatic routing to a self-hosted service outside the local network, set `MEDHA_FACTORY_AUTO_PROFILES` to its eligible profile IDs. The gateway also enforces configured cost ceilings. The factory can use an operator-seeded `medha_native` profile with a compatible local checkpoint.
4. Enable `MEDHA_SANDBOX_ENABLED=true` on a Docker host that enforces resource limits. Build the pinned Python candidate image with `docker build -f backend/app/sandbox/images/Dockerfile.python -t medha-sandbox-python:3.11.18-v2 .`. Set the configured Docker group to the socket's group on that host. Native builds use authenticated platform workers running the appropriate SDKs. [Build workers and receipts](APP_FACTORY_BUILD_WORKERS.md)
5. Run `docker compose --profile agent --profile factory up -d --build`. The existing sandbox worker consumes application builds and agent sandbox jobs. The model coordinator has no Docker socket. For an existing deployment running the API separately, start `PYTHONPATH=backend python -m app.factory.worker --role coordinator` and `PYTHONPATH=backend python -m app.factory.worker --role builder` in separately permissioned environments.

For a separately provisioned native or remote build broker, set `MEDHA_SANDBOX_QUEUES=sandbox` on the Compose deployment and run the standalone factory builder with the platform-specific credentials.

For a server that supports OpenAI-compatible JSON Schema responses, set `MEDHA_FACTORY_SCHEMA_PROFILES` to its comma-separated profile IDs. The planner sends its task schema to those profiles and validates every returned plan before approval. A malformed plan gets one automatic correction per revision within the remaining token budget. The activity log shows the validation feedback. Eligibility, schema size and output capacity count toward profile selection.

On a slow inference host, `MEDHA_FACTORY_MODEL_TIMEOUT_SECONDS` sets the time limit for a coordinator assignment and its provider calls. The default is 180 seconds and the supported range is 1 to 3600 seconds. Native checkpoint inference in Compose needs `MEDHA_INSTALL_NATIVE=true` and a checkpoint mounted read-only at `MEDHA_NATIVE_CHECKPOINT` inside the coordinator.

The coordinator needs access to the model gateway and database. The builder handles verification. Candidate applications run in isolated containers. The public API does not need a Docker socket.

## Running a project

Sign in, open **App Developer**, choose a project and submit a brief. The CTO proposes requirements, architecture, feature specifications, task acceptance criteria and file ownership. Review its open questions and submit changes or approve. Ready tasks run up to the requested concurrency. Each attempt receives a private file snapshot, a model budget and a lease. The integration engine validates ownership and file hashes. A failed check can trigger a bounded repair plan. Owner revisions preserve eligible completed work and its history.

The dashboard shows agent workspaces, hashes, downloadable patches, integration checks and build evidence. An authenticated event stream supports resuming with a cursor. Generated source remains private to the project. Each supported platform must have a measured passing build before the overall run can complete. Source can be downloaded once integrated, including when a native toolchain is unavailable.

For the sample task-management brief, `python scripts/factory_demo.py --help` describes the live, authenticated CLI. The website example and task manager acceptance tests drive the production API, scheduler and verifier using recorded inference. The hardened CI job runs generated application tests, starts each web server, probes HTTP, and uploads the verified ZIPs and evidence as `medha-app-factory-demos`.

## Execution coverage

The local web builder supports standard-library Python applications with HTML, a `server.py` entry point on port 8080 and functional unittest files under `tests/`. The planner receives the contract before assigning files. Other toolchains require a compatible build worker. The research tool can read permitted project evidence and public documentation. File changes use validated owned snapshots and patches. Shell execution and native builds remain inside their respective build environments.

The retained 63,648-parameter Nivaru science pilot completed a real CPU gateway call during development and returned invalid planner JSON. The CTO rejected that output. The live trials with self-hosted coding models and the two downloadable Docker-verified examples are recorded in [validation results](VALIDATION.md#app-factory-web-delivery).
