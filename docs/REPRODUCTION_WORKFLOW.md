# Paper and dataset reproduction workflow

## Scope and architecture

This milestone connects owned project uploads, the model gateway, the agent
worker, approved Docker execution, verification, Studio and downloadable reports.
The first supported methods are CSV descriptive statistics and ordinary least
squares with an intercept. A real configured model writes the analysis program
and proposes its plan. Product code never substitutes a scripted model, executes
generated Python in the API, or infers model quality from fixture tests.

The owner selects a retained paper, an exact passage and quotation, a retained
UTF-8 CSV, numeric columns and units, and an explicitly declared reported metric
and comparison tolerance. CSV inputs are limited to 8 KiB to fit the existing
bounded verifier and source archive. Scanned papers requiring OCR, arbitrary
scientific methods, binary artifacts and new scientific packages are outside
this first workflow. Unsupported inputs fail explicitly.

`app.reproduction` is a facade over existing `AgentRun`, `AgentStep`,
`AgentVerification`, `SandboxJob` and `Artifact` records. No new database table
or migration is needed. Creation stages all source snapshots and mandatory
criteria in the same transaction before the run can be claimed. Agent and
sandbox flags remain off by default. Existing owner grants, rate limits,
allowances and global/user/run budgets continue to apply.

## Data and execution contract

A versioned reproduction contract binds both original document hashes, the
selected passage hash and exact quote, the analysis CSV text hash, method,
columns, units, owner-declared target/tolerance and fixed test sources. It lives
in the private run flags. Large source text is stored through the existing
owner/run content store; the model obtains it as labelled untrusted data through
`context_fetch`. Uploaded CSV is never inserted into trusted criterion arguments:
a bound reference is resolved by the verifier on the server.

The model writes `analysis.py`, using standard-library Python, to read fixed
`data.csv` and `config.json` inputs and produce `result.json`. It must copy the
fixed source/test files exactly. The ordinary sandbox tool path supplies all
execution and exact action approvals. A fixed, reviewed unittest program runs
the analysis against the selected data and changed datasets, compares fresh
results with independent references, and checks the exported result. This catches
ordinary hardcoding but does not establish hostile-code attestation.

Required checks cover contract/source integrity, result schema, independent
numeric recomputation and units, quote provenance, and structured sandbox tests
plus lint. Plan approval can add criteria but cannot remove or weaken these
checks through either the reproduction facade or generic agent API. Failures
use the existing bounded repair loop. Cancellation, exhausted budgets and
inconclusive evidence retain partial reports.

## Events and user workflow

The `/reproduce` page uses existing upload routes and the same agent controls
and SSE event schema: `step_started`, `step_finished`, `text_delta`, `tool_call`,
`approval_required`, `verification`, `budget`, `done`, `error`. The owner can
inspect sources, review the plan, approve exact actions, watch progress and
cancel. No inference or generated-code execution runs in a request handler.

After current mandatory checks pass, publication reads complete, hash-bound
workspace-read receipts already captured by verification. It never reaches into
the sandbox host filesystem or creates new work on a terminal run. An immutable
Artifact archive stores the tested source, report, manifest, plot and reviewed
interactive viewer. Studio imports the exact analysis source revision with its
proof metadata; subsequent edits do not inherit that revision's test evidence.

The UI plots structured finite numeric data using trusted rendering code. It
does not execute generated HTML or JavaScript. Downloadable HTML is constructed
by the reviewed exporter, with escaped data and no external network dependency.

## Threat model and scientific boundaries

- Every project, source, passage, run, job, content object and artifact is checked
  against the authenticated owner and selected project. Authentication precedes
  feature checks; no public execution or download surface is added.
- Original reads verify source hashes. Frozen snapshots survive ordinary source
  metadata changes; unavailable current evidence cannot create a fresh verified
  claim. Publication rechecks proof integrity and workspace revision.
- Source text remains tainted, including CSV headers and paper quotations.
  Exact approval is required for high-risk tool actions under existing policy.
- Publication is idempotent and serializes on the owned run; quotas and fixed
  export paths prevent unlimited archives and traversal. Secrets are rejected
  or scrubbed by existing gateway/content boundaries and never placed in logs.
- Docker shares a host kernel. Structured test results are not proof against
  hostile Python altering its test process; retain the existing sandbox threat
  model and worker-host hardening requirements.
- A passing computation check and an owner-declared paper target match are
  separate outcomes. A correct calculation that differs from the target is
  reported as a discrepancy. Exact quote matching is not scientific entailment,
  confirmation of method equivalence, or physical experimental reproduction.

## Implementation order and validation

1. Freeze the passing existing-suite baseline and source/API contract.
2. Add source-bound contracts, fixed independent tests and mandatory verification.
3. Add authenticated creation/publication/report endpoints and immutable exports.
4. Connect uploads, plan/timeline, results and Studio in the frontend.
5. Run meaningful integration/security tests, all retained suites and hosted CI;
   publish one coherent feature commit after the gates pass.

Baseline at `d25eaf4`: 1,481 Python passing executions, 36 Docker-dependent skip
executions (21 distinct cases), zero failures; 36 frontend tests pass; npm ci,
lint and production build pass. No dependency was added. Live model validation
requires the owner's selected profile, credentials and explicit allowances.
GitHub publication and CI are source delivery; operating FastAPI, PostgreSQL,
the agent worker and the Docker-capable sandbox worker requires a runtime host.

## Operator setup

Use the existing [workspace setup](WORKSPACE_SETUP.md),
[gateway configuration](MODEL_GATEWAY.md) and
[worker threat model](SANDBOX_THREAT_MODEL.md). Do not commit a private profile
configuration or environment file. This feature adds no dependency or migration.

1. Apply the existing migrations. Select and configure an enabled tool-capable
   model profile; declare its real context/output limits and current prices.
   The reproduction default reserves up to 4,096 output tokens per call.
   Provider credentials remain environment values, never profile JSON values.
2. Set explicit owner/day/global token and estimated-cost allowances. Set
   `MEDHA_AGENT_ENABLED=true` and `MEDHA_SANDBOX_ENABLED=true` only on the intended
   deployment. Frontier profiles also need the frontier flag and owner allowance.
   No provider, expenditure or model tier is selected automatically.
3. Grant the owner the seven required tools and matching permissions. The
   following operator command replaces the complete tool grant; review existing
   grants first and include any other deliberately retained permissions:

   ```sh
   PYTHONPATH=backend python -m app.agent.tools.configure --user-id OWNER_ID \
     --tool context_fetch --tool evidence_search \
     --tool workspace_read --tool workspace_write --tool workspace_list \
     --tool run_python --tool run_tests \
     --permission context:read --permission project:read \
     --permission workspace:read --permission workspace:write \
     --permission sandbox:execute
   ```

4. Build the pinned images on the dedicated Docker-capable worker host and run
   the execution gates there:

   ```sh
   docker build -f backend/app/sandbox/images/Dockerfile.python -t medha-sandbox-python:3.11.18-v2 .
   docker build -f backend/app/sandbox/images/Dockerfile.node -t medha-sandbox-node:24.22.3-v2 .
   MEDHA_REQUIRE_AGENT_DOCKER_TESTS=1 python -m pytest backend/tests/test_sandbox_docker.py backend/tests/test_reproduction_docker.py -v -rs
   ```

   Start the API, frontend and independent agent/sandbox workers. The existing
   Compose `agent` profile wires these processes; only the separate sandbox
   worker receives the host Docker socket. Production requires deliberate TLS,
   session/origin configuration, database/storage operation and host hardening.
5. Run the live provider smoke with the selected owner/profile before a live
   demonstration:

   ```sh
   PYTHONPATH=backend python -m app.gateway.smoke --profile PROFILE_ID --user-id OWNER_ID
   ```

   Smoke confirms transport and usage behavior, not scientific or coding quality.
   Follow [the synthetic walkthrough](../examples/reproduction/README.md), then
   evaluate a real paper/dataset with an independently reviewed reference answer.

The reproduction defaults are 160 steps, 3,600 elapsed seconds, 120,000 tokens,
USD 1 estimated run cost, 4,096 output tokens per model call, 24 calls per tool
and two repair attempts. These are ceilings, not a promise of completion within
that amount. Daily/global allowances can be tighter. Time spent waiting for
approval counts toward elapsed time; a stopped run retains its partial report.

## Evidence and delivery boundaries

The report records original source hashes, the exact quotation, selected method,
units, owner-declared target/tolerance, measured metrics, mismatch or match,
assumptions, unresolved issues, verifier records, source revision and accounting.
The ledger preserves each call's profile ID. Provider/model names are explicitly
labelled as profile configuration at publication; this release's existing ledger
does not freeze names against subsequent operator profile edits.

Exports contain `analysis.py`, the frozen inputs and tests, `result.json`,
`report.md`, `plot.svg`, `web/index.html` and `reproduction-manifest.json`.
Manifest hashes bind every other exported file. A Studio copy records evidence
for its original imported source revision; later edits and restores do not
inherit the tested badge. The browser viewer is useful but browser interaction
has not been established by Python execution checks.

GitHub Actions tests the application and the real pinned Docker execution path
without provider calls. Publishing a GitHub branch/PR does not operate the
stateful FastAPI, database, model and workers as a public service. Live provider
smoke, real-model research quality and a hosted production demonstration remain
separate owner-run gates until actually measured.
