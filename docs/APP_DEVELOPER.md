# App Developer software execution

## Architecture review through 6a9fb7f

The Next.js workspace opens /factory. Its FastAPI router authenticates the caller and scopes FactoryRun to a project and owner. The coordinator claims a fenced lease, calls the gateway through planning.py and specialists.py, validates the graph, waits for approval, and schedules independent owners. A worker only sees its owned files and authorized dependencies. Integrated files are quota checked. The builder uses the same database and the separate factory queue in sandbox/worker.py.

The single-agent worker uses ToolRegistry, grant checks, SandboxClient and agent/verify/engine.py. Its Python and Node commands are restricted to scripts and built-in test modes. The factory has a separate trusted build verifier. Expanding the agent command allowlist would let an unrelated agent request compiler and browser privileges. Keep this privilege in factory verification only.

The existing Python verifier uses separate snapshots for tests and HTTP startup. The newer node_web@1 profile compiles a browser client for a Python web server. Its dependency resolver and guarded repair flow already preserve revision history. Mobile and desktop builds depend on configured remote workers. None of these contracts exercises an application with its own Node HTTP server and an interactive browser inside the build container. The workspace needs to distinguish worker availability from successful execution and expose per-attempt verification without disclosing another project's files.

## Implementation and acceptance plan

| Files relative to repository root | Acceptance |
| --- | --- |
| backend/app/factory/profiles/registry.py, backend/app/factory/{planning,specialists,node_contract,repair}.py and backend/app/factory/node-{package,lock,tsconfig}.json | Select a versioned Python or Node web contract. Reject conflicting, unpinned and unauthorized manifests before execution. Preserve task ownership and quota checks. |
| backend/app/factory/{models,state,engine,router,telemetry,verification,events}.py and backend/alembic/versions/0021_developer_workers.py and backend/app/db.py | Persist the selected runtime and builder availability. Reject stale evidence. Scope versioned source and report downloads to the run owner. Reuse cancellation, budget, lease and approval checks. Feed measured failures to repairs. |
| backend/app/sandbox/runner.py, backend/app/sandbox/images/{Dockerfile.node_web,node_web.cjs,browser.cjs}, backend/app/factory/node_build.py | Isolate builds from the host and network. Build strict TypeScript with locked tooling. Require functional tests, a real API and server response and a measured Chromium interaction. Missing tooling cannot pass. |
| frontend/src/components/workspace.tsx, frontend/src/app/factory/{page.tsx,brief.tsx,run.tsx,types.ts,factory.module.css} and frontend/tests/factory.test.mjs | Expose App Developer in the same workspace. Select runtime, show health, approvals and measured attempts. Keep original URLs functional. |
| backend/tests/test_factory_{node,runtime,node_demo,native_specialist,profiles,demo}.py, backend/tests/{test_sandbox_security,test_migrations}.py, .github/workflows/medha-workspace.yml, .env.example and docker-compose.yml | Test policy failures, isolation, cancellation, revision integrity and repair. Exercise real Docker builds separately from model fixtures. Preserve the Python and research suites. |
| medha_local_llm/{coding_pilot,coding_specialist}.py, medha_local_llm/tests/test_coding_specialist.py, docs/CODING_SPECIALIST.md and evals/capability/coding_specialist_cpu.json | Train a bounded native CPU model from scratch. Evaluate unseen values and wording before and after training. Record actual scores separately from worker results. |
| README.md, scripts/factory_demo.py, docs/{APP_FACTORY,APP_FACTORY_BUILD_WORKERS,DECISIONS,DEPENDENCIES,APP_DEVELOPER,SANDBOX_THREAT_MODEL}.md | Document image preparation, trust boundaries, model results and missing platform tools without claiming unobserved verification. |

Do not deploy or flash devices. Mobile and desktop workers require their own toolchains. Operating system verification requires a real boot trace. Robotics requires a defined target, a simulator and independent motion tests before hardware consideration. Unsupported targets must not silently pass through a web build.

## Verify a TypeScript server

Apply migration 0021 to the existing database and use the [normal setup](APP_FACTORY.md) for the coordinator and dedicated builder. The worker needs the audited image ID. On a separate Linux Docker worker with enforced cgroup limits, build from the repository root.

```sh
docker build -f backend/app/sandbox/images/Dockerfile.node_web -t medha-sandbox-node-web:24.22.3-v1 .
export MEDHA_NODE_WEB_IMAGE_ID="$(docker image inspect --format '{{.Id}}' medha-sandbox-node-web:24.22.3-v1)"
```

Pass that ID only to the sandbox worker. Set up the other profiles per the [worker guide](APP_FACTORY_BUILD_WORKERS.md) before checking the entire fleet. The health command requires all selected profiles.

```sh
PYTHONPATH=backend python -m app.factory.profiles.registry --with-pdf --with-server
MEDHA_REQUIRE_AGENT_DOCKER_TESTS=1 python -m pytest -v -rs backend/tests/test_factory_node.py backend/tests/test_factory_node_demo.py backend/tests/test_factory_native_specialist.py
```

1. Open **App Developer**, choose a project and request a web application. Select the Node.js server option (`web_runtime=node_server`). For example, request a searchable travel catalogue with a filter button and an API. The existing Python and TypeScript-client options still use their own execution contracts.
2. Review the proposed file owners, requirements and tests before approval. The builder supplies the package manifest, compiler settings and lock. Changing those inputs or writing package-manager configuration fails validation. Use built-in Node modules. Arbitrary third-party packages and install hooks are outside this profile.
3. The worker compiles the same source twice, once for the tests and again for a fresh browser run. Both outputs must hash identically. It requires passing Node tests, HTML on port 8080, a JSON health response, and a visible result change after a browser click. A heartbeat indicates an available image and daemon. Only the report records execution.
4. Pause to fence outstanding work, then resume to reschedule it. Cancel ends the run. No stale result can publish through an invalidated lease. A repair plan must retain the original file owners and regression suite and identify the tasks to retry. Approve it before execution. Missing images or unavailable workers require operator intervention.
5. Download a revision's source and JSON report from its history. Compare the SHA-256 of the ZIP to `source_sha256`. The Node deliverable is a reproducible source archive with build scripts. Failed snapshots remain available for diagnosis and cannot be downloaded as successful builds.

## Meaning of the tests

The travel case uses recorded planner and specialist responses. It injects TS2322, requires a new approval and checks the repaired source against the same two tests. Offline runs simulate worker measurements. The Docker job sets the required flag to execute the actual candidate. Its browser probe is a smoke test of one action. Test counts alone cannot establish that a generated application fulfills every requirement. The [native training experiment](CODING_SPECIALIST.md) measures a separate, much smaller coding task.
