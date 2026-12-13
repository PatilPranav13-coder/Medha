# Engineering execution programme

## WP0 audit of main at 5204cce7

Acceptance requires a trace from an authenticated brief to executable evidence,
the boundaries of each reusable worker, an inventory of missing gates and a
repeatable regression baseline. The inventory covered 498 tracked files,
including 308 Python files. The following paths are relative to backend/app
unless otherwise indicated.

| Boundary | What exists and should stay | What is missing on this revision |
| --- | --- | --- |
| frontend/src/app/factory and factory/router.py | Project membership check, owner-scoped run, plan review, controls, task and event timeline, patch, source and build downloads | Profile selection, per-phase measurements and historical builds |
| factory/planning.py, model_io.py and gateway | Budgeted gateway call, constrained CTO schema, one correction, required QA and security dependencies and platform selection | A typed choice of executable stack and exact output contract. Provider quality is a separate evaluation |
| factory/graph.py and specialists.py | Acyclic dependency ordering, unique case-insensitive file ownership, bounded patch and exact path checks. Context from declared dependencies and owner project search. Custom roles have restricted tools | No compiler contract. A specialist description gives no execution capability |
| factory/engine.py, state.py and models.py | SQL leases, attempt fences, budget reservations, retries, owner approval, integration, two bounded replans, cancellation and crash recovery. The planner receives prior check summaries | Structured causes and durable per-attempt verification. A passing flag alone cannot establish the source tested |
| agent/worker.py, tools/registry.py, tools/policy.py and verify/engine.py | Separate single-agent queue, tool schemas, approval policy, untrusted context and verifier with current-file evidence. Sandbox jobs use sandbox/jobs.py and worker.py | Do not route Factory through a second planner or grant specialists general tool or shell access |
| sandbox/runner.py, workspace.py, checks.py and images | Docker CLI on a separate worker. Cgroup preflight, bounded stdin transfer, read-only unprivileged offline containers, argv restrictions, timeouts, cleanup, resource samples, structured unittest and node:test counts | Node has no TypeScript compiler. Existing image check inspects the ID then launches a mutable tag. No approved package supply chain |
| factory/worker.py, verification.py and web_probe.py | Coordinator runs plan/task, builder runs verify. For local web, Python standard library, unittest, Ruff and a fresh loopback GET checking HTML and title | No compilation or client test, no API or served asset check. An HTML shell can pass while the interactive app fails |
| factory/builds.py | Deterministic bounded source ZIP, secrets and path checks, optional HTTPS remote platform receipts, authenticated size and digest recheck | No compiled local distribution. Native SDK workers, signing and physical validation are external |
| factory/telemetry.py, evals and CI | Heartbeats, sampled GPU utilisation, deterministic agent evals, separate Docker and PostgreSQL jobs, recorded demo adapter | Heartbeat alone proves neither toolchain availability nor successful generation. No multi-host capacity reservations, QEMU, robotics or simulation gate |

### Delivery sequence and gates

1. **WP1**. Extend the web target with a reviewed Node/TypeScript client and Python API contract. Require pinned inputs, actual isolated compilation, nonempty client and server suites without skips, security checks, independent HTTP observations and an owner download whose digest matches the tested bytes. Inject a bad revision, retain its evidence, require approval for repair and rerun all checks. Test missing infrastructure and deny unsafe manifests before execution.
2. **WP2**. Expand the locked dependency catalogue independently. Require registry and hash enforcement, offline reuse, deterministic resolution, tamper and provenance tests. No model-selected URLs, installation hooks or online execution.
3. **WP3**. Exercise the complete repair and regression loop on held-out projects, including browser workflows, persistence and negative tests. Keep recorded responses, live inference and real container evidence separate.
4. **WP4**. Add authenticated platform worker capabilities and reservations to the existing broker. Require a build and platform tests for each SDK on its supported OS. Signing and release stay owner controlled.
5. **WP5–7**. In order, require a reproducible Buildroot image with a QEMU boot assertion, a ROS 2/Gazebo waypoint and obstacle-stop trace, then PX4 simulation telemetry with communication loss and safety checks. No hardware actions.
6. **WP8–9**. Review scientific profiles against reference calculations before adding GPU scheduling and training recovery. Require licensed disjoint data and measured held-out results. No allocation of paid compute.
7. **WP10–11**. Extend the same project UI, then require cross-tenant, cancellation, recovery, adversarial, browser and end-to-end acceptance evidence. Publish separate results for recorded inputs, live models, isolated execution and hardware.

### Baseline before changes

Local Python 3.12 and Node 24. Backend pytest in four groups passed 1,640
and skipped 16 Docker cases. Legacy backend discovery passed 79 and skipped 15
(overlapping coverage). Native model 46, web search 27, safety 5, red team 7,
capability 26 with 6 Docker skips, deterministic agent 26/26 with zero
verification-label violations, frontend 42/42. Ruff, ESLint, TypeScript,
secret and whitespace checks passed. The local daemon lacks enforced cgroups.
The dedicated GitHub Actions container job must run the strict gates. A local
skip, coordinator heartbeat or successful download is insufficient proof of execution.
See also [sandbox boundaries](SANDBOX_THREAT_MODEL.md), [App Factory](APP_FACTORY.md)
and [validation](VALIDATION.md).

## WP0 review of main at 8f0bc6d

The audit above describes an earlier baseline. The current web path uses
the existing ownership graph, SQL attempts and owner review. The builder
selects a reviewed profile in `factory/profiles/registry.py` and executes
fixed stages in `profiles/execution.py`. The separate agent tool registry
does not acquire compiler permissions. The resolver and build-time cache
implement WP2 for the reviewed TypeScript and optional PDF package pins.
The CI task board uses recorded specialist responses and real Docker and
Chrome execution. A live, owner-authorized coding model is still required
for the remaining WP3 gate. Native SDKs and later labs remain gated.

The review found that a passing stage label could conceal missing test
counts or contradictory measurements. The coordinator now verifies
commands, compilers, image IDs, zero exit codes, test counts, lint coverage,
asset hash, HTTP and API status, and any repair baseline before publishing.
New receipts include a checksum. Existing receipts still undergo measurement
checks. The API rechecks the saved attempt and source when serving a build.
A checksum detects accidental changes and cannot authenticate an untrusted
builder. Source remains inspectable after a failed build.

## WP1 operator guide

The new workflow is part of the existing web target. In App Factory select
**TypeScript client and Python API**, or use `web_runtime: "typescript"` with a
web target when creating a run. The default `auto` preserves portable Python
projects and recognises TypeScript plans. The profile choice survives restarts.
The CTO must assign client.ts and tests/client.test.mjs alongside server.py
and the Python tests. The coordinator generates the three reserved manifests
from the reviewed catalogue. It never asks the model to copy integrity strings.

### Installation on an isolated Linux builder

Review the images on the machine that runs the Docker daemon. Docker BuildKit
is required. Prepare images before processing any user input.

```sh
python -m alembic -c backend/alembic.ini upgrade head
docker build -f backend/app/sandbox/images/Dockerfile.python -t medha-sandbox-python:3.11.18-v2 .
docker build -f backend/app/sandbox/images/Dockerfile.node -t medha-sandbox-node:24.22.3-v2 .
docker build -f backend/app/sandbox/images/Dockerfile.web -t medha-sandbox-web:1 .
export MEDHA_FACTORY_NODE_WEB_SHA256="$(docker image inspect --format '{{.Id}}' medha-sandbox-web:1)"
export MEDHA_FACTORY_PYTHON_APP_SHA256="$(docker image inspect --format '{{.Id}}' medha-sandbox-python:3.11.18-v2)"
PYTHONPATH=backend python -m app.factory.profiles.registry
```

Keep the approved IDs in the builder configuration. The health command exits
nonzero on missing pins, missing images or inadequate limits. A matching ID
is a local trust decision, not a signature. Keep previous image IDs to replay
older builds. The coordinator and web process need no Docker socket. Use the
[worker instructions](APP_FACTORY.md) with MEDHA_AGENT_ENABLED and
MEDHA_SANDBOX_ENABLED. Only the trusted builder should have socket access.
The older remote web service cannot override a requested TypeScript build.

### Contract and verification

| Step | Gate |
| --- | --- |
| Prepare | Validate the bounded source tree, file ownership and exact JSON declarations in medha.build.json, package.json and package-lock.json. WP1 uses the reviewed compiler and denies Python packages. WP2 adds one optional locked PDF runtime |
| node_web@1 | Compile one self-contained strict ES2022 module, no project plugins or imports. Limit to 1 CPU, 512 MiB, 35 seconds per stage. Only client.js can be exported. Run tests/client.test.mjs against that output in a fresh Node container |
| python_app@1 | Compile Python files in memory. Run unittest discovery with Ruff correctness checks and a separate Ruff security scan. Limit to 1 CPU, 256 MiB, 25 seconds per stage |
| Independent probe | Start server.py on loopback port 8080 with a fresh snapshot. Require a title and module tag for /client.js, matching HTTP asset bytes, JavaScript media type and GET /api/health returning HTTP 200 JSON with ok equal to true |
| Publish | Require positive test counts, no failures or skips, expected image IDs, current revision and matching source, asset and ZIP hashes. Recompute on download |

Each stage has 32 PIDs, 8 MiB temporary storage and 64 KiB diagnostic bounds.
Resource peaks are sampled when available. The existing 180-second builder
deadline, lease fencing, cancellation, owner approval, token budget and 16 MiB
per-run archive budget apply. MEDHA_FACTORY_REPAIR_LIMIT can lower the default
two repair rounds to one or zero. Missing tools block the run. Structured
diagnostics contain codes and locations, never raw process output. The Build
centre shows the current evidence and saved versions. Owners can download
failed source via `/attempts/{attempt_id}/source` and verified distributions via
`/builds/web?attempt_id={attempt_id}` under the existing run URL. Review generated
code before running it. Keep execution isolated even after a passing build.

### Permanent regression and limits

The deployment test in backend/tests/test_factory_demo.py uses recorded
model responses. It introduces TS2322, requires a second owner approval, tests
the corrected client and the Python/SQLite registration, session, task CRUD
and ownership flows, then compares the served asset with the downloaded ZIP.
The strict CI job sets MEDHA_REQUIRE_AGENT_DOCKER_TESTS=1. Its versioned evidence
and ZIPs are in the typescript-task-board directory of medha-app-factory-demos.
Locally, the protocol fixture and unavailable-worker path exercise orchestration
only. No live provider, browser interaction with the generated app, universal
package installer, arbitrary domain acceptance, security certification, native
SDK or hardware result follows from this gate. An app can still implement
unhelpful tests or misrepresent its own health. The independent HTTP probe
checks a bounded contract. The project's additional business requirements
need separate acceptance tests.

## WP2 locked dependency resolution

Acceptance requires exact static declarations, an allowlisted origin, verified
bytes on initial acquisition and cache reuse, fail-closed profile selection,
an actual PDF round trip offline and two identical source and distribution
digests when file order changes. CI records both runs in `pdf-replay/replay.json`.
This is a repeatability test for the application ZIP under fixed toolchains.
Docker image IDs can vary across rebuilds and must be reviewed separately.

The optional `python_pdf@1` profile extends the Python image with the repository's
pypdf 7.2.0. Start from the WP1 instructions, then run on the same builder.

```sh
docker build -f backend/app/sandbox/images/Dockerfile.pdf -t medha-sandbox-pdf:1 .
export MEDHA_FACTORY_PYTHON_PDF_SHA256="$(docker image inspect --format '{{.Id}}' medha-sandbox-pdf:1)"
PYTHONPATH=backend python -m app.factory.profiles.registry --with-pdf
```

Request a TypeScript and Python application with PDF support. Review the
requirements.txt assignment before approving the plan. The resolver accepts
one declaration of `pypdf==7.2.0`, either in requirements.txt or an equivalent
static pyproject.toml project dependency. It rejects version ranges, extras,
markers, install options, additional indexes, local files, custom backends,
duplicate declarations, dependency shadowing and unrecognised packages.
The coordinator generates requirements.lock with the approved SHA-256 and
sets the selected profile in medha.build.json. The builder re-resolves the
request and checks the lock, profile, runtime version and exact image ID before
publishing. Standard-library projects keep their original profile.

The build service fetches only the operator catalogue over HTTPS. Its
content-addressed cache is private to the image builder. A corrupt entry stops
the build. Operators must discard that entry before fetching a replacement.
The execution worker never downloads packages. For a standalone download use
the reviewed runtime or prepare an isolated Python 3.11 environment from an
approved local wheelhouse before launching the app.

```sh
python -m pip install --no-index --find-links=/approved/wheels --require-hashes --no-deps -r requirements.lock
python server.py
```

The supported packages have no required transitive runtime dependencies on
the selected Python and Node versions. New releases, dependency graphs and
scientific profiles require independent review, updated catalogue entries and
negative tests. No general-purpose resolver or package mirror is exposed.

## WP3 repair and live model gates

The debugging fixture must reject a client type error, repair it, discover
an independently observed unhealthy API, require a second approved repair and
rerun the complete suite. The failed versions must remain inspectable. The
final application must pass registration, task creation, editing, reload,
logout, login and deletion in Chrome. A separate live-model gate requires
an authorized planner and real specialist responses, without fixture substitution.

### How a repair is constrained

For the full-stack profile the coordinator seals the original test tree and
file-to-task assignments. A repair plan identifies responsible tasks. Each
specialist receives the structured error and excerpts limited to its own
workspace. Compiler locations are measured. Python and Node traceback hints
are untrusted, bounded and limited to existing paths. Hints never determine
verification status. The verifier refuses unchanged source or altered tests
before starting a job. Only an explicit owner revision can change the acceptance
baseline. If the tests themselves were wrong, revise the brief and review the
new plan. An infrastructure failure consumes no automatic repair round.

The browser check runs only in CI. It pins the reviewed task-board ZIP by
SHA-256 before opening Chrome. A temporary loopback bridge forwards a fixed
set of routes to the server through an isolated Docker client by bounded JSON
on stdin. The application still has no network interface beyond loopback, no
host mounts, no credentials and no published port. A changed ZIP needs review
before updating the digest. This is neither a general preview host nor permission
to run arbitrary user JavaScript on the CI host. The debugging directory contains
the versioned repair record and a separate browser result after success.

### Check the live planner separately

```sh
PYTHONPATH=backend python -m app.factory.preflight
```

The operator sets MEDHA_NATIVE_CHECKPOINT to a trusted local checkpoint. The
command measures a full-stack planning request with that tokenizer and the
gateway's conservative admission estimate. It returns nonzero on load or
context failure. A ready result only means the prompt fits.

For a separately configured gateway, use an owner session and the existing
authenticated demo client. Reopen the run in App Factory to review each plan.
Do not pass secrets on the command line.

```sh
python scripts/factory_demo.py --origin "$MEDHA_ORIGIN" --project "$PROJECT_ID" \
  --model "$MODEL_PROFILE" --web-runtime typescript
```

The two retained native pilots failed preflight. The science checkpoint needed
1,880 input tokens in a 128-token window. The coding checkpoint needed 2,335
in a 256-token window. The gateway estimate for this brief was 3,430 before
reserving response space. Neither checkpoint generated this application.
The next live gate needs an owner-authorized instruction model with context
and output capacity for the planner, subsequent task prompts and repair
context. Record the resulting run and evidence separately from CI. No such
model is configured here, so live acceptance and advancement to WP4 remain open.

For the optional offline web requirements model and measured limits, see [the native planning experiment](WEB_PLANNER.md).

### WP3 permanent website benchmark (Test A)

`backend/tests/test_factory_tourism.py` sends the specified tourism request
through an authenticated project. The strict CI job trains the native v1
requirements planner on CPU. Its predictions must include search, filtering,
responsive layout and an API. The existing planner adapter assigns the
work. The test checks that no specialist starts before the owner approves.

Specialist model responses come from reviewable text fixtures. The real
specialist harness, scheduler, integration, profile resolver, compilers,
tests and artifact routes handle the result. The example is a read-only
guide with six Indian destinations, a JSON directory, locally combined
search and category filters, and expandable details. No external data
provider, tracking or booking service is involved.

The agent-sandbox job in `medha-workspace.yml` runs this gate. It uses the
same pinned images and separate loopback bridge as the task board. Only the
exact reviewed tourism distribution is allowed into the browser. It has its
own read-only route list and no general proxy. Chrome must check navigation,
horizontal overflow at 375 and 1280 CSS pixels, filtering, empty results,
reset, guide details, valid API data and a missing-resource response.
The job publishes the tourism directory in `medha-app-factory-demos` only
after the browser passes. Inspect the two ZIPs, the planner digest and
build measurements in evidence.json, the separate browser.json and the
two viewport captures. A changed fixture or compiler output requires
independent review before any digest change.

Without the strict worker environment the same test exercises the unavailable
path. It uses a fixture tagger unless MEDHA_WEB_PLANNER_DIR identifies a
trained checkpoint. It must stay blocked and expose no build in either
case. A passing local test is evidence of this boundary only. Test A does
not establish autonomous generation of source by a live coding model.

### WP3 project management and debugging benchmarks (Tests B and F)

The version 2 TypeScript task board in `test_factory_demo.py` uses the
project-management brief. A user can create and rename projects, assign
and move tasks, filter the dashboard and delete empty projects. The example
uses a fresh `taskboard-v2.sqlite` in a disposable workspace. It does not
migrate or modify older sample databases. The Python-only task manager
continues to use the simpler task brief.

The strict job checks two Node tests and seven Python tests. The Python
suite restarts the server against the same database and verifies that the
session, renamed project and assignment survive. It also checks invalid IDs,
duplicate project names, cross-account reads and writes and deletion of a
project containing tasks. The offline PDF replay adds an eighth Python test.

Test F introduces a type mismatch and a false API health result. Each
requires a new approval. The browser exercises the reviewed, repaired
distribution using a second project to prove filtering. The final ZIP must
match the digest for Test B. Inspect the three attempts in
`debugging/evidence.json` and the separate steps in `debugging/browser.json`.
This is a recorded specialist replay. Live diagnosis and repair remain open.
