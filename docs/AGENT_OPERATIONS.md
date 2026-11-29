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

Every final report has a verification summary. During WP2, verifiers are an explicit
integration seam and reports remain unverified. Model prose cannot set the report's
verification badge. Execution tools require the separately enabled sandbox worker;
the general tool registry is added in WP5.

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
- Live provider smoke: `PYTHONPATH=backend python -m app.gateway.smoke --profile ID`.
- Docker isolation, real-model evaluation and production operation are separate
  owner gates. A passing offline fixture establishes only its tested boundary.
