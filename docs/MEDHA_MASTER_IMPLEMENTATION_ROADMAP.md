# Medha master implementation roadmap

**Owner direction:** Medha AI — independent AI research and engineering platform. Build ten interconnected systems, retaining working components. Product surfaces: Medha Chat, Research, Studio, Engineering and Model Lab. Skills/connectors, memory, file intelligence, artifacts, agents and verification are shared services, not separate disconnected products. Reference baseline 7c670fde23bbd47969690abf4784986ec1d92000; [audit](POST_MERGE_TECHNICAL_AUDIT.md), [matrix](MEDHA_CAPABILITY_MATRIX.md), [architecture](MEDHA_ARCHITECTURE.md), [tickets](MEDHA_ENGINEERING_BACKLOG.md).

## Development order (owner's latest specification)

| Sequence | System | Scope / deliverable | Gate before advancing |
|---:|---|---|---|
| 0 | Continuous foundations | Release protection, browser regression, migration/security evidence; review logo PR 8 | Required checks, approved branch and verified browser behavior |
| 1 | Advanced AI Chat | Unified real streaming, stop, durable generations and revisions, model status, export/search | Interrupted/reopened long conversation, no lost version or false success |
| 2 | Projects & Memory | Context budgets, project knowledge, scoped preferences, archive/move/export | Multi-session project and no cross-project leakage |
| 3 | File Intelligence | Durable ingestion, structured PDF/DOCX/XLSX/code, optional OCR/vision later | Answer and cite known page/cell/region; safely reject malformed input |
| 4 | Medha Agent Engine | Planner, task state, durable queue, registry/policy, isolated execution and verification | Restart/retry/cancel a multi-step task; actual outputs and approval logs |
| 5 | Medha Skills & Connectors | Versioned skill manifests; scoped local files, GitHub and web connectors first | Authorized repository inspection using registered skill; deny unauthorized writes |
| 6 | Medha Artifacts | Typed documents, reports, code, charts, diagrams, presentations, preview and versions | Create/edit/restore/export artifact with exact version and safe preview |
| 7 | Medha Coding Studio | Dynamic multi-file generation, test/build/repair, isolated preview, Git review/export | Build a novel expense dashboard from requirements, run tests and export |
| 8 | Medha Research Lab | Rights-aware full-text evidence, hypotheses, protocols, verified synthesis | Evidence-linked computational study, independent review and reproducibility |
| 9 | Computational & Engineering Lab | Scientific workers, numerical libraries, parameter sweeps, one reference-validated vertical at a time | Reproduce trusted numerical case with units, uncertainty, versions and limitations |
| 10 | Native Medha Foundation Models | Real 1B training, instruction tuning, serving/evaluation; distributed and multimodal research later | Sealed quality benchmark, measured GPU run and approved promotion; no parameter-count claims |

The above is product integration order. A narrow shared queue/worker contract can be introduced at file-intelligence stage to avoid duplicate infrastructure, then generalized in Agent Engine. Native data curation, evaluation harness work and approved hardware planning proceed in parallel; no expensive GPU run until explicitly authorized. Do not delay the application until native parity; use temporary opt-in baseline adapters.

## Dependency graph

```mermaid
flowchart LR
 S0[Release safety] --> C[1 Chat]
 C --> P[2 Projects and context]
 P --> F[3 Files]
 F --> A[4 Agent engine]
 A --> K[5 Skills and connectors]
 K --> AR[6 Artifacts]
 AR --> ST[7 Studio]
 ST --> R[8 Research agent]
 R --> E[9 Engineering tools]
 D[Rights-approved data] --> G[Approved CUDA pilot]
 G --> T[10 Native training and evaluation]
 T --> GW[Promote validated native checkpoint]
 GW --> C
 A --> Q[Sealed agent evaluation]
 Q --> R
 E --> PILOT[Approved institutional pilot]
```

This graph expresses delivery sequencing and integration, not a requirement to wait for every later native milestone before chat; gateway tests use existing fixtures/baselines. Research and model quality are continuously evaluated.

## Milestones and resource needs

- Foundation: existing CI runners, local browser test harness, repository admin approval for protection. No paid service required by design.
- Assistant and document milestones: CPU development, PostgreSQL and browser, bounded parsing workers. New dependencies need justification/pinning and owner approval under AGENTS.md. Test both SQLite and PostgreSQL.
- Agent and productivity: PostgreSQL job leases first, separate worker hosts/containers, image pinning, output storage, fake connectors; approval required for real external scopes. No arbitrary shell on API host.
- Science: versioned deterministic calculations and approved scientific images; reference datasets and expert reviewers. Select reference-validated civilian engineering examples, not production-ready or safety-certified designs. Add one solver at a time.
- Model research: rights-cleared corpus, reproducible training manifests, checkpoint storage, GPU with measured headroom, expert-reviewed evaluation. Do not equate application unit tests, training loss or architecture size with intelligence.
- Production: private staging, coordinated DB/object backup and restore, metrics, scoped identity, load tests, incident exercises and independent review; no external deployment until owner approves.

## Model development gates

The verified architecture tests assert 1,006,751,232 parameters (1B: 38 layers, hidden 1536, 12 query/4 KV heads, vocab 32768, context 4096) and 1,001,103,584,256 (1T: 128 layers, hidden 27648, 216 query/24 KV heads, same vocab/context). Both are tied-embedding scratch designs; 1T meta-device count is not allocated/trained weights. See [1B research](MEDHA_1B_RESEARCH.md) and [1T research](MEDHA_1T_RESEARCH.md).

- Data: review actual underlying rights, attribution, versions, hashes and grouping; run existing factory and prepare_1b split leakage checks, seal independent evaluation families. Never use private project files automatically. Report tokens/docs/domains and held-out contamination checks.
- 1B pilot: approximately 2.01 GB BF16 weights alone, 16.11 GB FP32 parameter/gradient/AdamW state (decimal), excluding activations and overhead. A 24 GB GPU is a candidate with short sequence/microbatch and activation checkpointing, not a proven minimum; prefer 40–80 GB headroom for first measured pilot if approved. Verify CUDA/BF16 support and actual storage including optimizer, temporary replacement and separate export. Use documented 20-step pilot then resume on identical manifest; record peak VRAM, tokens/s, losses, software versions and actual checkpoint hashes. No run claimed here.
- Meaningful pretraining: owner-approved token/compute budget based on measured throughput, reviewed dataset, validation schedule, checkpoints and sealed held-out evaluation; native SFT and preference/tool-use datasets separately curated.
- Benchmark: general knowledge, math, reasoning, science, programming, retrieval, citations, instruction following, tool use, long context, agent completion and engineering computations. Compare prior Medha and selected baselines with the same tasks/context/tool permissions/budgets, record latency/tokens/cost/hardware and reviewer uncertainty. Publish model cards and failures; promote only on predeclared thresholds.
- Distributed: test FSDP2, tensor and pipeline parallel implementations on small model; compare outputs/gradients, tied embedding synchronization, deterministic data position, sharded restart, communication/throughput. Scale to 1B distributed only after small proof.
- 1T: BF16 weights ~2.002 TB decimal; ideal FP32 AdamW state ~16.018 TB before overhead. Current topology calculator rejects impossible ideal floors, not verifies real GPU peaks. Need full-shape distributed forward/backward/optimizer, sharded recovery and measured cluster pilot before approved training. No 1T job or procurement now. Multimodal model work begins with separately evaluated vision/audio data and architecture, not claimed from text model.

## Definition of done

For every milestone: reviewable PR; tests at unit/API/integration/migration/browser/security levels as applicable; pinned environment, no secrets; fixture-only network tests; documented limits; actual end-to-end evidence and measured quality/performance where relevant; owner review. A task is not complete merely because UI, interface or architecture exists. Agent claims require logged real tool actions; scientific claims require independent checks; model claims require trained checkpoint and held-out benchmark. Report skips explicitly. No public deployment, costly GPU runs or merge without approval.

## Owner review

Confirm the ten-system taxonomy as master scope (provided), order and quality gates; approve review/merge of PR 8 separately after visual tests; approve branch rules, dependency changes, connector scopes, compute budget and hosting only at relevant gates. The first implementation objective after release-gate review is reliable unified streaming and durable chat state. This is a planning commit, not completion of any unbuilt system.
