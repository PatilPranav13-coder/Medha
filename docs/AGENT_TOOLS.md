# Validated agent tools

The agent worker uses one registry for local research, memory, computation and
isolated workspace tools. It does not expose a shell, arbitrary HTTP requests,
host files, model credentials or operator configuration to the model. Tool
registration is application code; a tool result cannot register another tool.

## Contract and authorization

Every `ToolSpec` declares a name, description, input/result JSON Schemas, risk,
required permission, timeout, idempotency behavior and version. The registry
validates metadata and schemas on construction, validates arguments before a
handler, and validates bounded results afterward. Remote schema references are
not resolved. Unknown tools, invalid input/result, timeout and denied access
become stable structured errors; raw exception messages are never model context.

A call needs both an owner grant and inclusion in the run's tool allowlist.
`agent_tool_allowances` is operator-controlled. Without an explicit row, an owner
has only the local read/computation tools listed below. An explicit empty row
revokes all tools. There is no HTTP endpoint for granting oneself permissions.
The console obtains an owner-specific catalog from authenticated, flagged,
rate-limited `GET /api/agent/tools`. A new run starts with no selected tools.

Execution and network calls require approval unless explicitly preapproved for
the run. Once context is tainted, every write/execute/network action needs exact
approval, including a generally preapproved tool. Approvals bind the run, step,
criteria, exact normalized arguments, taint and a hash of the tool/policy version.
Changed definitions or grants cannot reuse an old approval. The runtime rechecks
the current lease, active step, grants and approval immediately before a handler.

Metadata-only audit rows record owner, run, step, tool, argument/action/policy
hashes, outcome, approving owner and time. Argument values are private step data,
not audit or application logs. Memory writes commit a stable action receipt in
the same transaction as the write. Recovery preserves that receipt, so a lost
response cannot duplicate a memory or recreate one the owner subsequently deleted.
Other side effects require their own durable idempotency support or must declare
non-idempotency and pause on uncertain outcomes.

## Built-in scope

| Tool | Risk | Boundary |
|---|---|---|
| `project_search` | read | Metadata for documents in the selected owned project |
| `evidence_search` | read | Local existing passage ranking, with stored provenance and scope rechecks |
| `memory_read` | read | The owner's global and selected-project memories |
| `context_fetch` | read | Bounded owner/run content-hash ranges |
| `csv_summary`, `linear_regression`, `brayton_sweep`, `decay_ode` | read | Existing registered, bounded deterministic computations; no generated code |
| `memory_write` | write | Create a bounded untrusted memory, with a stable per-action receipt |
| `paper_search` | network | Existing scholarly metadata normalization through fixed provider endpoints; no arbitrary URL or full-text claim |
| `workspace_read`, `workspace_list` | read | Separate sandbox worker's run-private snapshot |
| `workspace_write` | write | Validated relative path and quota-limited text file |
| `run_python`, `run_node`, `run_tests` | execute | Existing offline Docker worker and reviewed commands; no host execution or runtime installers |

Only the first eight local read/computation names are default owner grants.
Workspace tools additionally require `MEDHA_SANDBOX_ENABLED=true`; execution
fails closed if the worker, Docker or pinned image is unavailable. Automatic
NOTES.md context reads respect the effective workspace-read grant too.
Scholarly responses are bounded, redirects/proxies are disabled, and results are
untrusted. Tests use injected transports and never contact a live provider.

The agent evidence tool uses lexical retrieval. The existing optional semantic
helper remains available to reviewed application callers, but there is no agent
semantic-search tool in this package: its embedding calls do not yet share the
gateway's token/cost ledger. Enabling that route requires embedding accounting
first, so a tool cannot silently spend outside the run's declared model budget.

The optional root `websearch/` integration is deliberately not exposed as an
arbitrary `web_fetch` or general `web_search` tool. Its existing protections are
preserved; its DNS-validation/connection race needs a separately tested fix
before granting agent-controlled URLs. No alternate HTTP route bypasses that
decision.

## MCP adapter seam — not a shipped transport

The optional P1 MCP client is deferred. There is no live MCP discovery, process
spawn, credential forwarding or remote-server connection in this change. A
future transport must supply reviewed `ToolSpec` handlers to the same registry;
it must not bypass owner grants, schema validation, exact approvals or taint.

The official specification was read on 29 November 2026. The `latest` pages
resolved to revision `2026-07-28`. Its JSON-RPC requests carry protocol/client
metadata, tool listing is paginated, and results distinguish completed and
input-required outcomes. An implementation must negotiate supported versions and
validate response IDs and result types; silently copying an older handshake
would not establish compatibility. Tool annotations cannot grant authority.

Before enabling this seam, require an operator allowlist of exact server
identities/endpoints and reviewed tool/schema/version hashes, bounded responses,
timeouts, cancellation and pagination, no redirects or ambient credentials, and
no server-triggered host commands or unsolicited sampling. Map local tool names
without collisions. Treat returned text and schemas as untrusted, re-review
changes, and keep tokens scoped to their intended server. Authentication,
consent, SSRF and state-handle isolation need dedicated contract/security tests.
No MCP SDK dependency was added, and no MCP interoperability claim is made.

Official references:

- [Base protocol, revision 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/basic)
- [Tool contract](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)
- [Security guidance](https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/security_best_practices)

## Operating the policy

Use the operator CLI from `backend/` after migrating the database. Its `--help`
lists the explicit owner/tool/permission arguments. Review tool versions and the
run's requested allowance before granting writes, networking or execution.
Keep model and spending allowances separate: a tool grant never increases a
gateway budget, model tier, filesystem quota or sandbox resource limit.

```sh
python -m app.agent.tools.configure --user-id <id> --show
python -m app.agent.tools.configure --user-id <id> --include-safe-defaults --tool memory_write --permission memory:write
python -m app.agent.tools.configure --user-id <id> --deny-all
```

Every changing command replaces the complete grant. `--include-safe-defaults`
is explicit; tools are not silently added back after revocation. Grant workspace
reads/writes with their matching `workspace:read`/`workspace:write` permissions,
execution with `sandbox:execute`, and scholarly discovery with `papers:search`.
The run still needs to select those names and satisfy exact approvals. Supplying
only a permission or only a tool name grants no usable invocation of that tool.
