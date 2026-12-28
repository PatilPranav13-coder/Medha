# App Developer build workers

For the optional node_server@1 profile, see [Node.js and Chromium setup](APP_DEVELOPER.md).

The factory builder verifies one integrated source snapshot. A successful platform result records its measured checks, filename, byte count, SHA-256 and source digest. The authorized download route checks the current integrated source and the artifact bytes again. Each requested platform needs a passing result to complete a run. Independent successful builds remain available when another platform is blocked.

## Local web worker

Run the builder on a Linux host with Docker memory, swap, CPU and PID limits enforced. Set `MEDHA_SANDBOX_ENABLED=true` on the builder and make its local Unix socket accessible to the builder account. `MEDHA_SANDBOX_DOCKER_HOST` defaults to `unix:///var/run/docker.sock`. The API and model processes do not need Docker access. Build the pinned sandbox image on the worker before accepting jobs.

```sh
docker build -f backend/app/sandbox/images/Dockerfile.python -t medha-sandbox-python:3.11.18-v2 .
```

A portable web project supplies a Python standard-library `server.py` that serves a HTML page with a title at `GET /` on port 8080, plus `tests/__init__.py` and functional `tests/test_*.py` tests. Assets can live in `static/`. Run the delivered project by extracting `web-source.zip` into its own directory and starting `python server.py` there.

The worker runs these checks on the same immutable source revision:

1. Validate the bounded source tree and create a reproducible ZIP. Credential-shaped text, ambiguous filenames, reserved control paths and binary source entries fail the package check.
2. Run unittest discovery and pinned Ruff correctness checks in a disposable container. The suite must run at least one passing test with no errors, skips, failures or unexpected outcomes.
3. Start a fresh container, scan the integrated files with the selected Ruff security rules and launch the server as a separate process. A trusted loopback HTTP client checks the response status, content type and page title and measures startup time. Application stdout cannot provide the HTTP measurement.
4. Publish a runnable source distribution with its digest. Runtime files created during either check stay inside the disposable container.

Each container uses a read-only root filesystem, bounded tmpfs, no external networking, an unprivileged UID and limits on CPU, processes, memory, output and wall time. The worker transfers files through stdin. Host project directories, Docker sockets, deployment credentials and model settings are inaccessible to candidate code. Unit tests and the measured startup check cover their exercised cases. The security scan covers selected unsafe Python APIs; it does not certify the application.

Run the real container acceptance gate on a prepared worker:

```sh
MEDHA_REQUIRE_AGENT_DOCKER_TESTS=1 python -m pytest backend/tests/test_factory_builds.py -v
```

## Remote platform adapter

An operator-managed HTTPS service can supply an Android, iOS, macOS, Windows or web build worker. Set `MEDHA_FACTORY_<PLATFORM>_BUILD_URL` and `MEDHA_FACTORY_<PLATFORM>_BUILD_TOKEN` on the factory builder and the API serving verified artifact downloads. Platform names in environment variables are uppercase. For example, `MEDHA_FACTORY_IOS_BUILD_URL` selects an iOS build service. Configure a service only for platforms you intend to build. The endpoint may include a fixed path prefix. Nivaru appends the routes below and sends its bearer token on each request. Redirects are rejected. Project owners cannot supply hosts, callback URLs or credentials in generation requests.

The external service needs the corresponding SDKs, isolated build capacity, provisioned signing credentials where required, and private artifact storage. The operator owns this service. Keep deployment and signing credentials outside the environment that executes generated build scripts. A native worker should use a clean isolated VM with a preprovisioned SDK, controlled dependencies, resource limits, a deadline and an auditable test runner. iOS and macOS need Apple build tooling. Signing a distribution should happen in a separate trusted step when required.

### Worker API

- `PUT /v1/builds/{id}` receives `application/zip`, `X-Target-Platform` and `X-Source-Sha256`. Compute the digest of the received ZIP, validate every archive entry before extraction and deduplicate the job by ID. The ID binds the Nivaru account, project, platform and exact source digest. A repeated submission should return the same job.
- `GET /v1/builds/{id}` returns a JSON receipt with the same ID, source digest and platform. Supported statuses are `queued`, `running`, `failed`, `unavailable` and `passed`. The builder polls pending jobs for a bounded interval. Re-running verification reattaches to the same source-bound job. The external worker must enforce its own build deadline.
- `GET /v1/builds/{id}/artifact` returns the actual artifact bytes through the authenticated endpoint. The adapter reads the bytes and verifies the digest and size before marking the build successful. Bytes are checked again on download. Receipts are limited to 64 KiB and native artifacts to 64 MiB.

A successful native receipt has this shape. Substitute values measured during the actual build:

```json
{
  "id": "<Medha job ID>",
  "platform": "ios",
  "source_sha256": "<source ZIP SHA-256>",
  "status": "passed",
  "checks": {
    "tests": {"passed": 12, "failed": 0, "skipped": 0},
    "build": "passed",
    "security": "passed",
    "platform_tests": "passed"
  },
  "artifact": {
    "filename": "project.ipa",
    "size_bytes": 2048,
    "sha256": "<actual artifact SHA-256>"
  }
}
```

Report test errors and cancellations as failures. Remote web receipts use the measured `startup` check in place of `platform_tests`. A suitable installer or bundle extension is required for each platform. A configured remote service supplies its own SDK and runtime verification. The Nivaru adapter verifies that the worker receipt belongs to the requested source, that all required check evidence passed, and that the downloaded bytes match the receipt. Source downloads remain available independently of a native signing or build service.
