# Nivo Intelligence

[INT-02 project continuity](#int-02-project-continuity) extends the INT-01 dispatch and evidence flow below.

## Architecture audit and implementation plan

The signed-in Next.js workspace sends turns to `backend/app/api/conversations.py`. It owns safety responses, capacity, history, consent, memory and document retrieval, search, context trimming, citation filtering, cancellation and durable messages. Its deployment chat adapter in `services/ai.py` has a separate operator model catalogue. Agent runs use `agent/router.py`, the durable queue, `agent/worker.py`, the permissioned tool registry and `agent/verify/engine.py`. App Developer submits project requirements to `factory/router.py`. Its workers use the CTO planner, specialist graph, model gateway, builds, verification and bounded repairs. Lab runs freeze registered inputs in `workflows/router.py` and require a separate approval of their hash. These systems do not share a task record. An intake request needs an identity before any of these subsystems has created a run.

```mermaid
flowchart TD
    UI["Next.js /intelligence"] --> API["Authenticated preview and dispatch"]
    API --> U["Safety and typed understanding"]
    U --> C["Owner and project context references"]
    C --> R["Capability and model policy"]
    R --> P["Versioned plan and confirmation"]
    P -->|Chat, code, research| T["Existing conversation turn"]
    T --> E["Memory, sources and citation validation"]
    T --> M["Configured chat provider or authorized gateway"]
    P -->|Software| F["Existing App Developer queue"]
    F --> W["Planner, approval, specialists and build verification"]
    W --> G["Gateway allowance and ledger"]
    M --> G
    P -->|Calculation or simulation| L["Lab input review and approved execution"]
    P -->|Unavailable| B["Explain missing capability"]
    E --> O["Read owner-scoped evidence"]
    W --> O
    L --> O
    B --> O
    O --> UI
```

## Acceptance criteria and files

* `backend/app/intelligence/{__init__,understanding,contracts,context,planning,routing}.py` classify all ten intents. Reject malformed proposals. Select authorized profiles within capacity and budget. Untrusted evidence can inform an answer but cannot change the plan.
* `backend/app/intelligence/{models,router,orchestrator,dispatch,observation}.py` and `backend/app/{main,db,api/conversations,workflows/router}.py` attach one plan to one owner. Validate again on dispatch, preserve approvals and prevent replay. Cancellation must reach the underlying work. Only persisted evidence can support a success claim.
* `backend/alembic/{env,versions/0022_intelligence}.py` and `backend/tests/test_migrations.py` introduce and round-trip one table. Existing runs, conversation messages and gateway charges stay authoritative.
* `frontend/src/app/intelligence/page.tsx` and `frontend/src/components/workspace.tsx` expose preview, explicit dispatch, status, cancellation and handoff to the original product surfaces.
* `evals/intelligence/cases.json` and `backend/tests/test_intelligence_{understanding,routing,api}.py` exercise deterministic classification, model policy and authenticated end-to-end routing, including the seven requested prompts. No live inference or network is needed.
* `docs/DECISIONS.md` and this document record scope and configuration. No new worker, shell, dependency, autonomous approval or deployment.

## Use the intake

Apply `python -m alembic -c backend/alembic.ini upgrade head` to a backed-up deployment before starting the updated API. Sign in to the existing workspace and open `/intelligence`. Pick a project for software or Lab tasks. Public search defaults to off. Preview is local and stores the private classification, options and candidate reference IDs. Review the destination and confirm to dispatch. Refresh to observe an asynchronous run or open the linked conversation, App Developer or Lab page.

| Request | Result |
| --- | --- |
| `POST /api/intelligence/tasks` | Preview. Send `prompt`, optional `project_id`, `search_mode`, `platforms`, `tool_id` and `inputs`. |
| `POST /api/intelligence/tasks/{id}/dispatch` | Confirm with the same `prompt`. Changing the prompt or dispatching twice returns 409. A changed model decision requires a new preview. |
| `GET /api/intelligence/tasks/{id}` | Read the owner's current receipt. Refreshes use linked messages or runs and gateway usage records. |
| `POST /api/intelligence/tasks/{id}/cancel` | Cancel a preview, interrupt an active turn, revoke a proposed or approved calculation, or request cancellation through App Developer. |

All four requests require the workspace session and existing mutation protections. There is no client parameter for selecting a privileged profile, submitting a model decision or granting approval. The current intake starts a new conversation for chat, research and code. Continue it in the workspace. Message deltas stay on the original chat API. A receipt contains the final saved message. Preview context lists candidate IDs only. The turn builder retrieves authorized records again, bounds the prompt and wraps untrusted text. Preview candidates may differ from what fits the final prompt.

Example request for review in Computational Lab

```json
{
  "prompt": "Calculate the resistance and power for a DC resistor at 12 V and 2 A.",
  "project_id": "your-project-id",
  "tool_id": "dc_resistor",
  "inputs": {"first": "12 V", "second": "2 A"}
}
```

Choose `brayton_sweep` for a pressure-ratio sweep or `decay_ode` for a decay simulation. The same Lab schemas validate the fields. Check the actual input values and assumptions in Lab before approving the frozen input hash. Do not assume free text was parsed into inputs. Queuing a calculation or application proves only that its existing subsystem accepted the handoff.

## Configuration

* Ordinary conversation and code use the operator's existing workspace chat catalogue by default. Research uses the original evidence pipeline, with extractive answers when synthesis is unavailable. Missing citations are reported as insufficient evidence. Code replies are drafts and have no build evidence.
* `MEDHA_INTELLIGENCE_GATEWAY=true` opts the intake into the agent gateway for chat, coding and optional synthesis. Configure the existing agent feature flag, profiles, daily allowances and global budgets first. The normal workspace chat endpoint keeps its original policy. App Developer always uses the authorized Factory profiles and worker budgets. The automatic profile restriction, schema overhead and planning allocation are shared with the worker.
* `MEDHA_INTELLIGENCE_CLASSIFIER` optionally names an authorized schema-capable gateway profile for review after confirmation. Only gateway plans can use it. It may add exact excerpts to the deterministic classification. Operator policy, workflow, tool inputs, permissions and risk are fixed. Invalid output stops dispatch. The gateway charges review calls and rechecks affordability before the next handoff.
* `MEDHA_INTELLIGENCE_BENCHMARKS` optionally points to a trusted, operator-managed manifest. Use the original `evals.capability` release-gate reports at `<manifest-directory>/<profile-id>/metrics.json`. Set the manifest's `benchmark_sha256` to the shared benchmark fingerprint and map profile IDs under `profiles` to lowercase SHA-256 digests of those exact report bytes. Verify the deployed weights, quantization, provider, model and server revision before pinning. Never place the manifest in an upload directory.

A score requires a passing, complete 210-task report with consistent category totals, matching provider, model, fingerprint and file digest. The registry uses multi-turn scores for chat, coding for code, instruction following for planning, knowledge/reasoning for research and verification, and text transformation for summaries. These are proxies. No matching production benchmark was available with this checkout. Unmeasured profiles have no score. The selector respects eligible preferences first, then ranks measured capability, tier, estimated cost, context, output capacity and stable profile ID. Preview does not reserve funds or guarantee live provider availability.

## Evidence and limits

* A conditional database write claims each plan. Newly created job links and assistant receipts share the transaction that creates the job or saves the answer. Cancellation prevents a late answer from committing. A silent provider is interrupted on disconnect or owner cancellation. If a process is forcibly terminated, a running request with no linked job may need manual cancellation. Queued jobs continue under the original worker lease rules.
* The task table contains private structured excerpts and model selection metadata. Gateway usage stays in its existing ledger. Unknown costs and token counts remain null. Owner, project, conversation, answer and job deletion cascade to linked task records. User text is excluded from request logs. Search remains subject to existing private-record and safety checks. Review the data-retention policy before enabling persistent previews publicly.
* A chat message has no automatic correctness grade. Citation checks verify references to saved snapshots, not factual truth. Lab checks require the saved result digest and verification flag. A successful Factory receipt requires the worker's checks and platform build evidence. A fresh run may have no evidence yet.
* English rules select one primary intent and retain up to 20 clauses. Workflow-specific planning stays with the selected subsystem. OS, robotics, aerospace and training are registered as unavailable. INT-01 does not connect to hardware, start training, generate a new model or deploy software.

## Reproduce the demonstration offline

```sh
python -m pytest -q backend/tests/test_intelligence_understanding.py backend/tests/test_intelligence_routing.py backend/tests/test_intelligence_api.py backend/tests/test_intelligence_acceptance.py backend/tests/test_migrations.py
cd frontend
npm test
npm run lint
npm run build
```

| Acceptance prompt | Observed in the authenticated test |
| --- | --- |
| Explain what a transformer model is. | Saved a fixture chat reply. No correctness grade. |
| Research a new battery technology. | Cited the uploaded synthetic trial document as [1]. The citation resolved to the matching passage. |
| Build a full-stack website. | Queued one existing App Developer run with a permitted fixture profile. No build or approval occurred. |
| Write a Python debugging utility. | Saved a fixture Python reply in a coding conversation. No code ran. |
| Develop a simulated robot. | Reported the simulator unavailable and rejected dispatch. |
| Design a minimal Linux OS. | Reported the isolated OS environment unavailable and rejected dispatch. |
| Train a small experimental language model. | Reported the training worker unavailable and rejected dispatch. |

The acceptance tests exercise routing and persistence. They provide no evidence of live model quality, production capacity or a completed website build.

### Local browser checks

A fresh headless Chrome profile used the built frontend and a disposable SQLite database on loopback. A private capacitor note returned a cited answer and the same citation survived reload. At 390 × 844 the unavailable robotics environment showed no start action and no horizontal overflow. A separate DC resistor task stopped for Lab approval. With 4.7 kΩ and 2 mA, the approved Lab tool returned 9.4 V and 0.0188 W. Reopening the task displayed the verified result. The shared Chrome test in `scripts/browser_signup.py` exercises the research handoff on CI.

## INT-02 project continuity

### Try it

1. Open a project in the workspace. Under **Memory**, save a decision labelled **Backend framework** with the value **FastAPI**. Give it a priority and optionally set an expiry in local time.
2. Save a second decision with the same label and a new value. Open **Intelligence**, select that project and ask which backend framework to use. Expand **Requirements and context**. Check the conflict count. A preview describes candidates and does not contact an inference service.
3. Start the task with a configured chat model. The receipt shows the categories selected after budgeting. Edit or delete the saved decision in the workspace and start another task. History and previously generated answers remain separate from live memory.
4. Upload a short technical note in the same project and request research on its contents. With synthesis disabled, the extractive receipt lists the cited passage only. Opening the conversation lets you inspect the source.
5. For project history, run and approve a calculation in Lab. Ask about that experiment in a new Intelligence chat under the same project. A matching result must pass its saved integrity checks to contribute metrics. The receipt labels it as past work. A new experiment still requires approval.

### Retrieval path

```mermaid
flowchart TD
    Request[Signed-in task] --> Safety[Safety and intent]
    Safety -->|eligible| Preview[Local project and memory lookup]
    Preview --> Review[Candidate references]
    Review -->|owner confirms| Route[Recheck model and workflow]
    Route --> Chat[Chat, code or research]
    Route --> Worker[App Developer first plan]
    Chat --> Rank[Current owner scope, expiry and conflict resolution]
    Worker -->|reviewed project references only| Rank
    Docs[BM25 passages and optional document vectors] --> Rank
    Past[Verified Lab metrics, build outcomes and code excerpts] --> Rank
    Rank --> Fit[Compress and fit untrusted records]
    Fit --> Answer[Existing answer or planner]
    Answer --> Receipt[Selected references and estimated sizes]
```

* `intelligence/context.py` performs local preview. `intelligence/records.py` represents candidate text only in memory. The existing JSON column stores category, origin, record ID, optional passage number, estimated size and compression status. Older receipts remain readable. The account preference marker contains no user ID.
* `intelligence/episodes.py` considers up to 16 recent task outcomes, 12 Lab results and six App Developer runs for the same project and user. It returns at most four matching records. Explicit requests about recent work can retrieve outcomes without shared keywords. Ordinary task summaries echo only matching topics from the current question. Lab metrics require a passing check and a matching result hash. Failed runs contribute status and recognized failure categories. Verified builds can supply short declared stack names from the associated plan. A planned framework is not proof of an installed dependency. Raw logs, previous answers and CSV payloads are excluded.
* Code retrieval checks at most two completed builds against their platform checks and source ZIP digest. It scans up to 96,000 characters per build across sorted files and at most 16,000 per file. A matching excerpt contains at most seven lines and 400 source characters. A valid digest establishes the source version. It cannot establish that the code solves a new problem.
* `api/conversations.py` uses current records at dispatch. Ordinary workspace chat shares memory ranking and compression. The Intelligence handoff additionally retrieves project history. Numbered evidence stays separate from unnumbered memory. The prompt fitter tracks exactly which blocks fit. Extractive fallback reports only saved project citations. Lab inputs and search queries never incorporate recalled text.
* `intelligence/factory_context.py` rechecks previewed project references when the existing planner prepares the first revision. Project decisions, matching documentation and previous work can inform the plan. The worker omits records changed after preview, ambiguous document positions and older references without a private fingerprint. Preview again to use changed records. Account preferences and global memories stay out. The worker checks the gateway estimate, optional schema, response reservation and daily allowance. It drops optional context when necessary. A stored selection describes preparation, not proof of a provider call or successful build.
* The UI groups references by category and origin. Prompt sizes are estimates, separate from usage charges. Retrieved material is untrusted. The planner and chat model can still make mistakes or repeat private information. Review generated deliverables before sharing them.

### Private memory commands

In the workspace, set **Web sources** to **Always** and type “Please, remember that I prefer Rust for backend examples.” The composer disables search and sharing for this message. Sending it works without a chat model. The acknowledgement identifies the account or project scope, and the Memory panel refreshes. The next ordinary question keeps your previous search setting.

In Intelligence, preview “Remember to build a website named Inkwell.” Confirming this plan saves a note. It cannot queue a website, schedule a tool, or request a model classification. Preview stores the prompt hash and a generic task description. Confirming requires the same text. Safety handling takes precedence.

* The private route covers commands starting with **remember** or **please remember**, including **please, remember**. Sensitive patterns, detected credentials, empty values and facts above 4,000 characters are rejected before transcript creation or editing. This filter cannot detect every sensitive string. Keep credentials out of chat.
* The saved memory and the assistant's acknowledgement commit together after scope and cancellation checks. Regenerating an acknowledgement leaves saved facts unchanged. Editing and resending an instruction is an explicit new save.
* An accepted instruction remains visible in the owner's chat transcript. Deleting the memory removes its live retrieval entry. Delete the conversation separately to remove its transcript. Command exchanges stay out of chat replay and contribution review. Replies previously generated from saved facts can still contain those facts.
* With semantic indexing enabled, the configured embedding service can receive the saved label and value after commit. A timeout leaves keyword lookup available. Superseded or deleted records cannot acquire a late vector. Future model calls may include relevant saved facts as untrusted context.

### Verification

Run `python -m pytest backend/tests/test_intelligence_context.py backend/tests/test_private_memory_commands.py` from the repository root and `npm test` in `frontend/`. The test suite uses temporary databases and controlled providers. The Chrome signup test also exercises a saved technical reference, a preview and the selected citation after reload. These checks cover behavior and privacy boundaries. They do not measure real-model reasoning or production latency.

### Conversation context and cited files

Use [Conversation context](CONVERSATION_CONTEXT.md) in the workspace to inspect or disable the older-turn summary and reopen the exact project passages cited by saved replies. The model's context budget applies after retrieval. A saved answer reports whether older extracts and how many saved memories entered its prompt. Intelligence previews are separate from completed reply receipts. The public catalogue routes never receive the rolling summary.
