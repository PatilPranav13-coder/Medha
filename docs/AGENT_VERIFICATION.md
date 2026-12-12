# Verification in the agent loop

Verification is evidence for the owner's approved acceptance criteria. It is not
a claim that every sentence from a model, all program behavior, or a physical
engineering design has been proved correct. Every final report includes a check
summary; missing, inconclusive, stale or corrupt evidence cannot produce the
`verified` status.

## Lifecycle and records

The plan proposes named checks and their exact arguments. The owner can edit them
before approving the plan. After an agent candidate is ready, the worker checks
each criterion, stores its evidence and checkpoints. Required workspace reads
and test executions use ordinary registry tools, allowlists, budgets, exact
approvals and the separate sandbox queue. A verifier has no host-code execution
path and cannot bypass an owner's revoked permission.

`agent_verifications` records the owner/run, proof step, repair round, criterion
index, verifier version, approved-criteria hash, candidate/workspace/artifact
hashes, status, evidence, limitations and a record digest. The record and proof
step complete transactionally. Identical retries are idempotent. Altered
collisions, another owner/run, expired claims and mismatched artifact versions
fail closed. Different criteria can have separate proof steps within one round.

A complete current round is `verified` only when every required record passes
and at least one check supplies deterministic evidence. Model review alone stays
unverified. `inconclusive` means the required evidence is unavailable or the
check's boundary cannot establish the claim. Reports retain that distinction.
An actual check failure sends bounded, labelled failure data back to the model
for repair. `max_repairs` defaults to 2 and cannot exceed 5; exhaustion ends the
run `failed` with its report and stored failures. Spending/step/time/tool limits
can stop this loop earlier. Cancellation and budget stops preserve applicable
partial records while forcing an unverified completion status.

Replay consumes recorded candidate outputs, verifier tool requests, observations
and repair feedback. It verifies record/transcript hashes and makes no new model
call, tool effect or verification claim.

## Check boundaries

| Check | Passing evidence | Limits |
|---|---|---|
| `schema_check` | Strict JSON matches an approved bounded schema | Structure only; refs, regexes, formats and combinators are rejected |
| `numeric_check` | Declared values/units agree with independently recomputed references | Four registered deterministic tools; explicit units, no implicit conversions or empirical validation |
| `citation_check` | Every structured citation resolves to an owned stored passage and exact quote | Source identity and verbatim spans; surrounding inference may remain unsupported |
| `tests_pass` | Owned completed sandbox job, fixed runner protocol, positive passing test count and no failures/errors | A skipped/empty suite or printed success text cannot pass; hostile runtime tampering remains a residual limit |
| `code_review_check` | The test evidence plus supported lint and secret/conflict scanning of all current workspace files | Python Ruff is supported; successful Node syntax checking alone is inconclusive for full lint |
| `consistency_check` | A different permitted cheap model returns structured unsupported-claim review | Fallible advisory evidence; no independent model or fallback to the original model is inconclusive |

## JSON and source checks

Candidate JSON is parsed with duplicate-key, non-finite number, byte, depth and
node limits. A target can be the final candidate or a selected complete workspace
file. File reads are bound to completed owned sandbox jobs, file SHA-256 values
and the current workspace revision; partial reads cannot masquerade as complete
artifacts. The context can contain a selected subset of files without pretending
that subset's hash is the whole workspace revision.

For a structural check:

```json
{
  "description": "Return a numeric answer with its unit.",
  "verifier": "schema_check",
  "arguments": {
    "schema": {
      "type": "object",
      "properties": {"answer": {"type": "number"}, "unit": {"enum": ["A"]}},
      "required": ["answer", "unit"],
      "additionalProperties": false
    }
  }
}
```

Numerical checks accept normalized inputs for `csv_summary`, `linear_regression`,
`brayton_sweep` or `decay_ode`, explicit `input_units`, and a nonempty list of
metric/value-pointer/unit-pointer checks. References use separate Decimal/formula
implementations, not an executor's own `verification.passed` flag. Relative
tolerance is capped at 1%; absolute tolerance is bounded against the independent
reference. A claimed unit must match exactly. These constraints and tolerances
are part of the owner-reviewed arguments.

Citation candidates use a JSON `text` and `citations` list, with markers such as
`[cite:PASSAGE_ID]`. Entries include `passage_id` and `quote`, optionally stored
source/passage hashes. The checker reloads actual `DocumentChunk` and `Document`
rows through owner/project joins. The quote must occur verbatim in both the
candidate text and the cited passage. Missing, foreign, duplicate, unused or
fabricated IDs and altered quotes cannot pass. Evidence stores hashes/offsets;
it does not promote a source's text into instructions.

## Executable checks

Example test criterion (the run must allow `run_tests`):

```json
{
  "description": "The Python unit tests execute and pass.",
  "verifier": "tests_pass",
  "arguments": {
    "language": "python",
    "command": ["python", "-m", "unittest", "discover", "-s", "tests"],
    "minimum_tests": 1
  }
}
```

The v2 pinned sandbox images include fixed read-only test helpers. Python uses
stdlib unittest result callbacks; Node uses its structured test events and
distinguishes declared tests from file wrappers. Candidate stdout/stderr are
bounded diagnostics, not a source of pass counts. Empty, all-skipped, todo-only,
malformed or incomplete measurements cannot pass. The sandbox worker validates
the helper protocol and adds input/output workspace, command and image bindings
itself. A model-supplied result or a result without a matching completed sandbox
job is not test evidence. A check that changes the workspace fails so that a
passing result cannot be attached to different files after execution.

`code_review_check` takes `language`, required `paths`, and `tests` with command
and minimum count. It requires `workspace_list`, `workspace_read` and `run_tests`.
The worker validates the owned inventory and scans all current workspace files,
so a plan cannot hide an added file by omitting its name. This release bounds a
review to 16 files and complete reads of at most 16,384 characters each; larger
reviews remain inconclusive. Source scanning covers a superset
of the changes from the run's initially empty workspace and checks supported secret
patterns and conflict markers; findings contain locations, never matched secret
values. Ruff 0.17.6 is reused from the existing approved dependency set, baked at
image build time and invoked with isolated configuration, no fixes/cache, and
the repository's correctness rule selection. No package installation occurs
at execution time. Node's built-in syntax check is reported honestly as a narrower
boundary, so a complete Node code-review pass remains unavailable.

These measurements are not hostile-code attestation. Arbitrary Python code
imported into a test process can tamper with that process's test machinery;
container isolation shares a host kernel. Independent owner-controlled tests,
hidden evaluation cases, versioned bindings and a hardened worker host improve
evidence but do not prove arbitrary code safe. See `SANDBOX_THREAT_MODEL.md`.

## Second-model review

`consistency_check` takes `{}`. It chooses a permitted cheap profile with a
different provider/model identity from the primary call, uses the same gateway
ledger and run/user/global budgets, and requests bounded structured lists of
unsupported claims and limitations. The actual successful stop-event profile
is checked after fallback; requesting a different model is not enough. No model
is chosen or credential entered automatically when the owner has not configured
one. This check alone cannot mark the run verified.

## External gates

Offline deterministic checks, registry/record integrity, fake-provider review,
repair and replay are testable without a live model. Real Docker helper execution,
image builds, PostgreSQL runtime, provider review quality and real-model task
quality are separate gates. Report them as **PENDING OWNER RUN** when unrun;
fixture success is not a model-capability or production-isolation measurement.
