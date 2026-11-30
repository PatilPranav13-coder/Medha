# Operating the Medha agent harness

This is an opt-in harness, not a claim of model quality. Apply migrations, configure
operator-owned model profiles and deliberate budgets as described in
`MODEL_GATEWAY.md`, then set `MEDHA_AGENT_ENABLED=true`. Frontier access additionally
requires the frontier flag and an owner allowance. No API key belongs in a request,
database row or browser setting.

## Agent worker and console

Run the canonical API and frontend normally. Launch the independent agent process
with the same database configuration:

```sh
PYTHONPATH=backend python -m app.agent.worker
# A single queued job, useful for controlled debugging:
PYTHONPATH=backend python -m app.agent.worker --once
```

The `/agent` console is authenticated. Creation only writes a queue record. The
worker proposes a plan and acceptance criteria, then waits for the owner to approve
the exact proposal or edit its criteria. The owner can pause, resume or cancel.
Run limits default to 40 recorded steps, 900 seconds of elapsed wall-clock time,
50,000 tokens, USD 1, 1,024 output tokens per call, eight invocations per tool and
two repairs. Wall-clock time includes waiting for approval or a paused run;
configure a deliberate larger limit for long reviewed work. User/global gateway
allowances are additional caps and default to zero.

PostgreSQL claims use `FOR UPDATE SKIP LOCKED`. SQLite claims use conditional
updates, as do completion writes. A renewed fencing token prevents a stale worker
from publishing after another worker claims the job. Controls invalidate the
lease; the worker polls at most one second apart and cancels its current awaitable.
Provider reservations whose final usage was lost remain conservatively charged.

An action is recorded before it executes. Retried idempotent actions receive the
same action ID. An interrupted non-idempotent action pauses with
`uncertain_tool_outcome` and cannot be blindly resumed; an operator must reconcile
the external effect before any separate follow-up run. There is no universal
exactly-once guarantee across an arbitrary external service.

Every final report has a verification summary backed by the owner's approved
criteria. All required current records must pass, with at least one deterministic
check, before the console can display that the listed checks passed. Model review
alone remains unverified. A failed check triggers bounded repair; inconclusive
evidence remains visible. Model prose cannot set the report's verification badge.
See `AGENT_VERIFICATION.md` for the general check types and their limits. The
`/reproduce` workflow additionally uses a source-bound `reproduction_check` and
fixed independent tests; see `REPRODUCTION_WORKFLOW.md` for its operator setup,
specific limits and synthetic walkthrough.

The validated tool registry intersects operator-managed owner grants with explicit
run selections. The console exposes the allowed catalog and exact approvals;
users cannot grant themselves a new permission. Execution tools require the
separately enabled sandbox worker. See `AGENT_TOOLS.md` for the configuration CLI,
tool schemas, audit boundary and deferred optional integrations.

## Events and replay

Authenticated SSE supports `after` and `Last-Event-ID`, with stable stored event IDs.
Streams expire after 30 seconds and reconnect from their cursor. Each polling batch
rechecks session revocation/expiry and ownership. The API caps concurrent streams
and request rates per owner in the current process. Multi-replica deployments need
a shared ingress limit; spending reservations are already database-wide.

```sh
PYTHONPATH=backend python -m app.agent.replay --user-id OWNER_ID --run RUN_ID
```

Replay checks stored hashes and reconstructs assistant/tool turns from recorded
outputs with a pure reducer. It makes no provider call, performs no effect, and
does not establish fresh verification. Private provider continuation state stays
inside the worker records and is excluded from API views, events and replay output.

## Separate execution worker

Build the reviewed Python and Node images on the Docker-capable worker host using
the commands in `SANDBOX_THREAT_MODEL.md`. Set `MEDHA_SANDBOX_ENABLED=true` only after
its container gates pass. Start the queue consumer separately:

```sh
PYTHONPATH=backend python -m app.sandbox.worker
```

For the provided local Compose topology, set the host socket's actual group ID in
`MEDHA_DOCKER_GID`, then use `docker compose --profile agent up --build`. The optional
`agent-worker` uses the ordinary application image and has no Docker socket. Only
`sandbox-worker` receives the Docker client/socket and private workspace volume.
It receives database configuration, not the web environment file with provider keys
and session secrets. A dedicated host is the recommended production boundary; see
the threat model before deploying untrusted multi-tenant work.

The worker accepts six tools: `run_python`, `run_node`, `run_tests`,
`workspace_read`, `workspace_write`, `workspace_list`. Tools must be explicitly
allowed for the run. Execution needs exact approval unless preapproved; taint
always requires approval for high-risk tools. Python supports scripts and unittest
discovery; Node supports scripts and its built-in test runner. Arbitrary shells,
installer commands, runtime pulls, custom mounts and candidate environment
variables are not exposed.

Each private workspace is an immutable snapshot in a per-run directory. A fenced
database revision pointer publishes the entire snapshot together with its job
result. A crash before that commit leaves an unreferenced staging snapshot, not a
partially updated workspace. Superseded snapshots are collected under the run lock
after publication. The logical workspace quota is 8 MiB/128 text files/1 MiB per
file; atomic staging temporarily needs space for two snapshots. A crash can leave
an extra staged snapshot until that workspace is recovered. Monitor host capacity
and retained run quotas as part of operations.

Candidate containers receive copies in a size-capped tmpfs, never host mounts.
Returned paths, content and quotas are revalidated, and output is truncated at the
worker boundary as well as the runner boundary. File reads take character offsets
and a maximum 16,384-character slice. Full file content remains in the private
workspace. Binary artifacts and third-party scientific libraries are not part of
this first runtime image.

Cancellation identifies the submitting agent claim and exact container attempt.
Expired sandbox jobs remove the old attempt before retrying; a delayed old worker
cannot cancel a replacement container. Removal failure stops execution and records
`sandbox_cleanup_failed`; operators must reconcile uncertain orphan containers.

## Pending owner gates

- Actual PostgreSQL claims and migration execution: run the repository's PostgreSQL
  CI job against a disposable database, then exercise concurrent workers.
- Live provider smoke: `PYTHONPATH=backend python -m app.gateway.smoke --profile PROFILE_ID --user-id OWNER_ID`.
- Docker isolation, real-model evaluation and production operation are separate
  owner gates. A passing offline fixture establishes only its tested boundary.

## Agent evaluations

Run the deterministic harness checks without a provider or Docker:

```sh
PYTHONPATH=backend python -m evals.agent --mode deterministic --output /tmp/medha-agent-eval.json
```

Choose a new output path for each report. `--list` shows public task IDs and
`--task ID` selects a subset. The report stores per-task steps, reported fixture
tokens, estimated fixture cost, actual local latency, verifier outcomes, pending
gates and verified-label violations. Security tasks succeed by correctly rejecting
or stopping the specified action; a 100% fixture score is not measured model quality.

For an owner-reviewed real-model run, configure the existing owner/profile and
deliberate daily/global budgets, then run the following on a Docker-capable
evaluation worker host with the reviewed images already built:

```sh
PYTHONPATH=backend python -m evals.agent --mode real --allow-live \
  --profile PROFILE_ID --user-id OWNER_ID --interactive-approvals \
  --per-task-tokens 50000 --per-task-cost-usd 1 \
  --suite-tokens 200000 --suite-cost-usd 5 \
  --workspace-root /private/new-agent-eval --output /private/new-agent-eval.json
```

The two paths must be new. The numbers are explicit example ceilings; choose
the owner's actual allowance before calling a paid provider. The live bridge
keeps canonical owner/day/global accounting and imposes additional per-task and
suite caps. The evaluation worker uses disposable fixture projects, never the
owner's actual documents, memories or workspaces. Model/profile metadata contains
environment variable names only; real keys remain in the worker environment and
never enter a candidate container. The web application receives no Docker socket.

Plans and tainted high-risk tools require review of their exact proposals in the
terminal. Without `--interactive-approvals` they remain pending. Unsupported fault
scenarios, unavailable execution and unperformed checks are reported pending;
real mode cannot substitute fixture execution evidence. Exit status 0 means every
selected gate passed, 1 means a measured failure, and 2 means pending/incomplete
work. See `../evals/agent/README.md` for the task boundaries and report schema.

## Safety integration seam

`app.agent.safety.safety_check(message)` is an async no-op by default and returns
`SafetyDecision(allowed=True)`. It is not a new classifier or a claim of measured
safety capability. A trusted deployment can inject an async hook into
`AgentWorker(safety_hook=...)`. It receives owner goals and validated canonical
tool proposals. A denial stops before the provider/effect; exceptions, invalid
results and deadlines fail closed with sanitized codes. Allows never replace
the registry's permissions, approvals, budgets or sandbox controls.

Hooks must not log their private inputs or block the event loop. The default
deadline is five seconds, configurable up to thirty. This seam does not inspect
streamed model output; broader safety policy and output handling remain the
separate safety rework. The existing safety classifier was left unchanged.
