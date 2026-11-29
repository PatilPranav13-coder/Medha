# Agent context boundary

WP4 assembles prompts for the background worker; it does not measure a model's
ability to remember, reason, or resist injected instructions. Full step records
remain private, owner-scoped database data. No tokenizer or vector dependency was
added.

## Budget and ordering

The input ceiling is the eligible profile context window minus reserved output
and a 256-token margin. The gateway independently rejects a request that does not
fit the actual selected profile. Assembly uses the gateway's conservative UTF-8
JSON/framing estimate, including tool schemas; an optional local tokenizer can
increase that reservation but never weaken it. Required system/task content that
cannot fit stops the run with `context_budget_exhausted` before a provider call.

The stable order is system instructions, goal and acceptance criteria, pinned
notes, structured summary, recent protocol turns, retrieved passages, and other
tool results. Recent assistant calls and all their tool replies form atomic
groups. The assembler cannot keep an orphan reply or silently change arguments.
Opaque Responses continuation is retained with its complete group or omitted;
it is never copied into an ordinary summary prompt or public report. Omitted and
clipped source counts are recorded in the checkpoint and budget event.

Owner-authored project instructions are task settings. Stored memories, uploaded
sources, workspace notes, tool outputs and model summaries are untrusted data.
Fixed labels delimit their JSON representation, with angle brackets escaped in
keys and values. These delimiters guide the model; the independently enforced
sticky taint/approval policy is the security boundary. Taint remains set even
when a source is omitted to fit the context.

## Retrieval and content storage

Project retrieval reuses the existing local BM25 and optional compatible-vector
retrieval. Automatic agent context uses local retrieval only. Explicit semantic
retrieval is opt-in; the wrapper rechecks project ownership and every stored
document/chunk after any provider await. Returned passages include their stable
chunk UUID, document ID, exact quote, page and source/passage hashes. Projectless
runs retrieve no project documents. Pinned memories belong to the run owner and
either its project or the owner's global memory.

The `agent_contents` table stores bounded text addressed by its sanitized SHA-256
within one owner/run. Limits are 1 MiB per object, 8 MiB per run and 256 objects.
Quota checks and publication share the caller's fenced transaction. A hash from
another owner/run is never readable. Deduplication preserves taint; retrieval
verifies stored integrity and rejects a newly recognized credential rather than
returning it or silently changing the addressed content.

Large tool results keep a head/tail preview plus a content hash. The
`context_fetch` read tool returns at most 8,192 characters per request, with a
next offset. It must be in the run allowlist. Historical/evidence previews use
the same canonical source objects that the worker stores, so advertised hashes
are usable. Full raw bounded records remain available even when their prompt
representation is clipped. Storage exhaustion ends the run honestly; nothing
is implicitly deleted to continue spending.

## Compaction and scratchpad

After history exceeds 60% of the input budget and has at least three complete
groups, a permitted cheap profile can summarize older groups while retaining the
last two. At most four compactions occur. The call uses the normal gateway ledger,
run/user/global budgets and cancellation fencing. No cheap profile means ordinary
bounded assembly, not an implicit provider choice. An explicit run profile is
respected. Every attempt is a recorded model step and resumes from a checkpoint.

A valid summary has exactly `goal`, `decisions`, `open_questions`, `files`,
`evidence_ids`, and `constraints`. Goal, every evidence ID and required acceptance
constraint must survive. Invalid/incomplete output keeps the raw history and
delays another attempt. A summary is itself untrusted. This schema validates
preservation of identifiers and required text; it cannot prove semantic fidelity
of decisions or omissions. Replay checks recorded hashes and applies the stored
compaction result without another model call.

If sandbox support and `workspace_read` are enabled for the run, context reads
`NOTES.md` through the separate sandbox queue. Its first read initializes an empty
scratchpad; later reads never overwrite it. The model can change it only through
the ordinary `workspace_write` permission and approval path. Notes are never read
from the web or agent worker host filesystem. Missing/unavailable notes do not
silently enable execution.

## Optional prompt-cache hint

`MEDHA_AGENT_PROMPT_CACHE_HINTS=false` by default. When enabled, only the Anthropic
adapter sends the documented five-minute automatic cache hint. Other providers
receive the same stable prefix without an invented cache field. Reservations and
estimated charges conservatively apply the 1.25x five-minute cache-write premium
to all input tokens; no hit discount is assumed. This deliberately overestimates
some cached calls. Official contract references are in `PROVIDER_CONTRACTS.md`.
No live cache hit, billing discount or latency benefit has been measured.

## Validation boundary

Offline tests cover 1,000 seeded randomized assemblies, atomic tool groups,
provider-state handling, delimiter injection, owner/run isolation, content quota
races, retrieval scope, compaction validation, stored-output replay and worker
budget/approval integration. SQLite migration upgrade/downgrade and PostgreSQL
DDL compilation are in the canonical suite. Actual PostgreSQL execution, live
summary quality and provider-cache behavior remain **PENDING OWNER RUN**.
