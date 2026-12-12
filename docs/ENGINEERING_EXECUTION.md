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
