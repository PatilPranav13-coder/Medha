# Sandbox execution threat model

## Status and security claim

WP3 introduces a separate, opt-in sandbox worker for bounded Python and Node
execution. The API and agent worker submit owner-scoped jobs; they do not execute
candidate programs. The sandbox worker alone controls Docker. Candidate code runs
in a short-lived container with an offline workspace. There is no host-process
fallback when Docker, its required controls, or a local image is unavailable.

**Actual Docker isolation tests are PENDING OWNER RUN.** Docker is absent in the
implementation environment. Unit tests using fake runners and command inspection
can establish application behavior, but cannot establish that a host kernel,
daemon, runtime, or image enforces isolation. Do not describe this implementation
as escape-proof or as a verified hostile multi-tenant execution service.

This document covers the execution boundary. Model quality, general prompt
injection resistance, scientific correctness, and complete verification remain
separate concerns. A successful container exit is execution evidence; it does not
establish that an answer, simulation, or test suite is correct.

## Assets and trust boundaries

| Asset or component | Trust and required protection |
| --- | --- |
| Owner runs, workspace files, job specifications and results | Private application data. Every queue operation is bound to both the owner and run. Other owners must not enumerate, read, alter or cancel these records. |
| Uploaded files, generated programs, test files and tool output | Untrusted data, including filenames, encodings, symlinks, resource use and apparent success messages. They cannot set Docker flags, mounts, images or worker credentials. |
| API and agent worker | Trusted application processes. They require no Docker socket. Execution requests become durable jobs rather than subprocesses in request handlers. |
| Sandbox worker and Docker client | Privileged infrastructure. They validate jobs, create isolated containers, transfer bounded files, collect results and remove the exact attempt's container. |
| Docker daemon and worker host | Trusted part of the isolation boundary. Compromise can expose host data and every workload managed by that daemon. |
| Image build context, pinned runtime images and fixed helpers | Trusted executable supply chain. Images are built and reviewed before accepting jobs; candidate content is never a build instruction. |
| Provider keys, database credentials, session secrets and host files | Never candidate inputs. The container receives no inherited application environment, host bind mounts, Docker socket or provider credentials. |

The sandbox worker may need a database credential to claim jobs. That is a
credential for trusted infrastructure, not permission to expose the database to a
candidate container. A compromised worker using the application's database role
could cross owner boundaries even when ordinary API queries are owner-scoped.
Use a dedicated worker host and restrict its credentials and database access to
the smallest practical scope; database row policies and narrower worker roles
are additional hardening, not claims established by this work package.

The checked-in [Compose configuration](../docker-compose.yml) puts the agent and
sandbox workers behind the `agent` profile and leaves feature flags off by
default. Only `sandbox-worker` mounts the Docker socket. It uses a separate
[Dockerfile](../backend/sandbox.Dockerfile), does not load the web `.env` file and
receives only its database URL, feature flags and workspace location. The
source-level separation checks are in
[test_sandbox_security.py](../backend/tests/test_sandbox_security.py).
They do not validate an operator's Compose overrides or the running host.

This local Compose template still shares a Docker host with the application and
database. Moving socket authority into a separate service isolates it from an
ordinary web-process compromise; it does not isolate the host or database from a
compromised Docker-controlling worker. A dedicated worker host is the preferred
deployment boundary for untrusted workloads. Provision socket permissions using
the actual host Docker group rather than assuming the template's default group
ID is correct.

## Execution controls and their limits

| Threat | Required control | Boundary of the claim |
| --- | --- | --- |
| Host command or Docker-option injection | The worker constructs argument arrays for a fixed Docker executable and fixed helper entrypoints. Only supported Python/Node commands and validated relative file paths are accepted. No shell interpolation or arbitrary image selection. | Candidate code can use its language runtime inside the container. A command allowlist is not an in-process Python/JavaScript sandbox. |
| Network access or exfiltration | Candidate containers use `--network=none`, publish no ports and receive no host network namespace. | Docker's `none` network retains container-local loopback. It does not prevent a candidate from printing information already present in its workspace. [Docker networking](https://docs.docker.com/engine/network/drivers/none/). |
| Host filesystem access | No candidate bind mounts or volumes. Inputs are transferred to a size-limited `/workspace` tmpfs. The image root is read-only, candidate user/group are non-root, and `--ipc=none` disables the normal writable `/dev/shm` mount. | Containers still expose runtime-provided devices and virtual filesystems. The ordinary filesystem write gate tests root paths, `/dev/shm` and the permitted workspace, not every kernel interface. [Bind mounts](https://docs.docker.com/engine/storage/bind-mounts/), [Docker IPC settings](https://docs.docker.com/reference/cli/docker/container/run/#ipc-settings---ipc). |
| Privilege escalation | Drop all Linux capabilities, set `no-new-privileges`, retain Docker's seccomp confinement and configured host LSM policy; never use privileged mode or host namespaces. | These reduce attack surface but do not remove kernel/runtime vulnerabilities. The deployed daemon must not override confinement with an unconfined policy. [Security options](https://docs.docker.com/reference/cli/docker/container/run/#security-configuration), [seccomp](https://docs.docker.com/engine/security/seccomp/). |
| Fork, memory, CPU or disk exhaustion | PID, memory, equal memory-plus-swap, CPU, wall-time, workspace-size, per-file-size and file-count bounds. Readiness fails closed when required Docker resource controls are unavailable. | Limits depend on the worker host's cgroup configuration. A Python allocation failure or arbitrary container error is not evidence that an OOM limit killed a workload. [Resource constraints](https://docs.docker.com/engine/containers/resource_constraints/). |
| Output flooding | Bound stdout and stderr as bytes arrive; truncate retained output, stop the offending attempt and report truncation. | A bounded result does not make its contents trusted or suitable for unescaped HTML rendering. |
| Path traversal or hostile export | Reject absolute, parent-traversing and invalid paths. Resolve inside the workspace; reject symlinks and special files. Validate both incoming files and exported results against quotas. | Container output, including any fixed-helper response, remains untrusted at the host boundary. Never extract an arbitrary archive into a host directory. |
| Runtime dependency installation | Build reviewed packages into versioned images. Runtime `pip`, `ensurepip`, `npm`, `npx` and Corepack installation paths are unavailable; no image pulls occur while handling a job. | Computation uses standard libraries. WP6 reuses approved Ruff 0.17.6 as a build-time-installed checker. Scientific packages and arbitrary dependency builds are not implicitly approved. |
| Crash, timeout or cancellation | Give every execution attempt a unique identity. Remove that attempt's container on cancellation, timeout or failure; fence stale database completions. | Killing only the Docker client does not prove that the container stopped. Cleanup must be observed against the daemon. Do not mark an uncertain non-idempotent effect safe to retry. |
| Stale worker cancels replacement work | Bind cancellation and cleanup to an attempt/job identity, not a broad run name that can identify a replacement. | A pause/resume or lease-replacement race must not let the old worker kill the new worker's container. |

Default limits in `SandboxLimits` are 30 seconds, 256 MiB of memory, one CPU,
32 processes, 64 KiB per output stream, an 8 MiB workspace, 128 files and 1 MiB
per file. Validation enforces bounded operator-selected alternatives. Container
tmpfs consumes the memory budget; its size is not extra RAM. Docker also notes
that tmpfs can reach host swap, so treat host swap, backups and diagnostics as
part of data handling, rather than assuming in-memory storage guarantees erasure.
[Docker tmpfs documentation](https://docs.docker.com/engine/storage/tmpfs/).

The fixed PID1 helper also receives a finite lifetime of
`ceil(timeout_seconds) + 15` seconds from container startup. It exits at that
deadline independently of the worker's polling loop. This is an additional stop
mechanism for a crashed controller, not proof that Docker removed every exited
container record. Normal completion still explicitly removes the attempt, and
daemon failures still require operational reconciliation. The implementation and
command tests do not substitute for observing this behavior on the worker host.

## Images and dependency boundary

The local candidate image names are:

- `medha-sandbox-python:3.11.18-v2`
- `medha-sandbox-node:24.22.3-v2`

The build files use the repository's version-pinned Python and Node base tags.
Runtime jobs use local images with `--pull=never`. No third-party scientific
package or new Python SDK is introduced by this boundary. Python's standard
library and Node's built-in modules define the initial dependency allowance;
the application's installed backend packages are not inherited by a candidate.
See [DEPENDENCIES.md](DEPENDENCIES.md) for the repository's dependency policy.

A version tag is not a cryptographic identity and can be retagged locally or
changed upstream. Production operators should record and approve built image
IDs/digests, verify their provenance, rebuild deliberately for security updates
and rerun the host gates after any image change. Do not advertise mutable tags
as reproducible, digest-locked builds.

## Residual risks and deployment choices

**Shared host kernel.** Ordinary Linux Docker containers share the host kernel.
Namespaces, cgroups and capability restrictions cannot prove the absence of a
kernel or runtime escape. Docker's own security guidance treats kernel security,
daemon control and configuration as parts of the boundary. A dedicated worker
host or VM limits the application assets exposed by an escape; it does not make
the container invulnerable. [Docker Engine security](https://docs.docker.com/engine/security/).

**Docker control is privileged.** Control of a rootful Docker daemon can be used
to start a container with a host root-filesystem mount. Treat access to its socket
as root-equivalent host authority. A read-only socket mount does not make the
Docker API read-only. The web container must never receive it. Keep the worker
away from unrelated production workloads and secrets, do not expose an
unauthenticated TCP daemon, and restrict who can deploy or modify worker code.
[Docker daemon attack surface](https://docs.docker.com/engine/security/#docker-daemon-attack-surface).

**Rootless Docker.** Running the daemon and containers as a non-root user reduces
the consequences of some daemon/runtime vulnerabilities. It still requires
effective resource controls. Docker documents that cgroup limits in rootless
mode require cgroup v2 and systemd, and controller delegation must be checked;
unsupported configurations may ignore those flags. The real PID/memory gates
must pass on the chosen host before enabling execution.
[Rootless mode](https://docs.docker.com/engine/security/rootless/),
[rootless resource limits](https://docs.docker.com/engine/security/rootless/tips/#limiting-resources).

**gVisor or stronger isolation.** gVisor adds a userspace kernel boundary intended
to reduce exposure to host kernel bugs. It has compatibility and performance
tradeoffs and still relies on host resource controls. A compatible runtime on a
dedicated host, or a separate VM per trust boundary, is an operator hardening
option requiring its own compatibility and isolation validation; this work
package does not claim a tested gVisor deployment.
[gVisor security model](https://gvisor.dev/docs/architecture_guide/security/).

**Result forgery and verification.** Candidate programs can deliberately print
passing-test messages, return fabricated measurements, tamper with tests they can
read, or supply misleading artifacts. Treat all results as labelled untrusted
observations. Hidden reference tests and independent verifiers must retain their
expected answers outside the candidate's workspace. Successful sandbox execution
alone must never promote an answer to verified.

**Control-plane and lifecycle failures.** A worker crash, daemon outage, host
reboot or failed removal may leave an uncertain result or orphaned container.
Recovery needs bounded attempt ownership and cleanup; it must not rerun an
uncertain effect as if it were known not to have occurred. Monitor retained job
records, host capacity and orphan containers, with a retention policy for private
workspace data. These are operational duties, not resolved by a prompt delimiter.

## Acceptance gates on the intended worker host

Build the checked-in sandbox images before running the gates. The build step is
an operator task and may need the version-pinned base images; job execution and
tests never download images or dependencies. From the repository root:

```sh
docker build -f backend/app/sandbox/images/Dockerfile.python -t medha-sandbox-python:3.11.18-v2 .
docker build -f backend/app/sandbox/images/Dockerfile.node -t medha-sandbox-node:24.22.3-v2 .
```

Then run the actual isolation gates:

```sh
python -m pytest backend/tests/test_sandbox_docker.py -v -rs
```

## Structured test and review measurements

`run_tests` uses a fixed, read-only helper in the v2 image. An optional visible
`review: true` argument requests the same tests plus the approved static checker.
The queue accepts `check_mode` only for the existing unittest-discovery and
Node test commands. It cannot turn an arbitrary argv into a host command.

Python measurements read the standard-library
[unittest TestResult](https://docs.python.org/3.11/library/unittest.html#unittest.TestResult)
object. Node measurements consume documented
[TestsStream events](https://nodejs.org/docs/latest-v24.x/api/test.html#class-testsstream)
under process isolation. The Node helper requires a forwarded declared-test event
with `entryFile`; the parent runner's successful empty-file wrapper does not count
as a test. Neither helper parses a printed `Ran N tests`, TAP summary, diagnostic,
or candidate-authored report file. Empty, skipped-only and TODO-only runs remain
inconclusive. Missing, duplicate, malformed, oversized or exit-code-inconsistent
protocol messages fail closed.

The helper protocol uses stdout independently from bounded diagnostics. Python
redirects ordinary stdout and stderr to the diagnostic stream before importing
candidate modules; Node forwards stdout/stderr event payloads as diagnostics.
For the bounded repair loop, each helper also emits up to four failure traceback
or error excerpts, capped at 8 KiB total, on that diagnostic stream. These excerpts
remain untrusted data and never supply the structured counts.
The worker validates the measurements again and adds hashes of the initial
workspace, resulting workspace and approved command, plus the pinned image tag.
These hashes are computed outside the candidate process. A helper-supplied binding
is rejected. Existing queue ownership, immutable specifications, publication
fences, resource limits and container removal remain required. A verifier must
check those stored bindings against the current artifact before treating the
measurements as evidence about it; a changed workspace cannot inherit an older
passing test result.

Review mode runs pinned Ruff 0.17.6 before candidate Python imports, with isolated
configuration, ignored noqa suppressions, a fixed `E4,E7,E9,F` selection and no
fixes. The binary is installed only while building the image. Node syntax checking
uses only the built-in `--check` operation and remains **inconclusive for full
lint**, even when syntax checks succeed. A complete code-review verifier also
requires the separate secret scan and applicable tests; these helpers do not
certify scientific correctness, test adequacy or absence of vulnerabilities.

**Residual integrity boundary:** a read-only helper and a separate protocol
stream prevent ordinary printed-output spoofing. They do not provide hostile-code
attestation. Python candidate imports share the interpreter with unittest and can
deliberately alter test objects or inspect inherited process state. Node child
isolation improves separation but is still a shared-UID/container runtime; an
actively malicious test harness is not proven unable to tamper. Passing records
must retain this limitation. Independent hidden tests, stronger process identities
or a hardened external verifier are later hardening work, not implied guarantees.

The dedicated Docker CI job additionally requires all daemon/image prerequisites:

```sh
MEDHA_REQUIRE_AGENT_DOCKER_TESTS=1 python -m pytest backend/tests/test_sandbox_docker.py -v -rs
```

With that flag, an unavailable daemon or either missing pinned image fails test
collection. CI cannot silently turn the entire isolation gate into skips.

Use `MEDHA_SANDBOX_DOCKER_HOST` for an approved local rootless Unix socket when
needed. The Docker-gated suite checks:

1. Only container loopback exists and an external connection fails, without DNS
   or a request to a live web service.
2. Ordinary filesystem writes outside `/workspace` fail; a workspace file can
   be returned.
3. A bounded fork stress probe hits the PID cap.
4. A bounded allocation probe is killed by the memory limit, with evidence
   distinguishable from a generic launch failure.
5. Both stdout and stderr flooding are truncated.
6. A timeout removes the container.
7. Cancellation after observing the candidate program running removes its container.
8. The pinned Node image executes a standard-library program and returns its
   workspace changes with no external network interface.
9. Python and Node declared tests produce structured passing and failing counts.
10. Empty, skipped-only and forged stdout summaries do not produce passing records.
11. Python review uses pinned Ruff and cannot suppress its checks with noqa.
12. Node syntax evidence remains inconclusive for full lint.
13. A timed-out or output-flooding check helper cannot publish passing evidence.

In ordinary local runs, each gate is explicitly skipped if Docker, a supported
local daemon or its pinned image is unavailable. A skip is **PENDING OWNER RUN**,
never a pass. When Docker
and the image are present but required controls fail, the gate must fail instead
of being silently skipped. Record counts, daemon/kernel/runtime versions, image
identities and any remaining limitations before enabling the worker for owners.

Official documentation above was reviewed on 2026-11-29. Reassess this threat
model after changes to images, execution helpers, host configuration, dependency
allowances, mounts, credentials or cancellation/recovery behavior.


## App Developer Node server and Chromium

Only a dedicated builder can select the two fixed Node server stages. A model cannot supply an executable, flags, mounts, image or environment. Each invocation uses a separate read-only, network-disabled Docker container with a non-root user, dropped capabilities, no new privileges, a 16 MiB private workspace and 96 MiB temporary browser storage during observation. The observer needs shared memory files up to 16 MiB. Source transfer and the test stage retain the 1 MiB per-file cap. Limits per stage are one CPU, 1024 MiB memory, 128 processes, 45 seconds and 16 KiB captured output. The parent verifies the source, the compiler digest, the image ID and the required checks before publishing a build. Missing or inconsistent evidence fails closed.

Chromium runs with its internal sandbox disabled inside this disposable container. The boundary is the container and its host kernel. Browser and server share the same container for the interaction check. Use a dedicated patched worker with an isolated Docker daemon and no production data. Do not point a host browser, a persistent profile or a production network at generated applications. The observer uses pipes and a separate JavaScript world and never returns raw page content. A click is a smoke check and cannot prove that the application or its tests are trustworthy. Do not treat a passing build as permission to deploy.
