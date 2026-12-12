# Medha AI

**An AI research and engineering laboratory for discovering, designing, testing, and building what comes next.**

Medha is an ambitious, research-first AI project. Its goal is to become a powerful working environment for scientists, researchers, engineers, and builders — not simply another chatbot that answers questions.

Medha should help a researcher move from an initial idea to a defensible result. It should be able to investigate scientific literature, formulate hypotheses, plan experiments, run computational studies, analyse results, design complex systems, write the software and engineering tools needed to realise an idea, and document the complete process.

> **Vision:** Build the AI research partner that scientists and engineers want beside them — a system that can reason across disciplines, use professional tools, create and test designs, learn from evidence, and help turn ambitious ideas into working results.

---

## Model Lab data pools

The canonical coding-model data pool is maintained in this repository:

- [Coding data-pool workbook](data-pools/coding/Medha_Coding_Data_Pool.xlsx)
- [Coding data-pool specification](data-pools/coding/MEDHA_CODING_DATA_POOL_SPEC.md)
- [Machine-readable source registry](data-pools/coding/SOURCES.json)
- [Coding data-pool usage guide](data-pools/coding/README.md)
- [Coding-model training goals](docs/goals/CODING_MODEL_TRAINING_GOALS.md)

The source registry is the machine-readable discovery entry point for other models and acquisition workers. Catalogues and source links are stored in Git; large raw datasets and approved training shards belong in configured object storage. Every training run must consume immutable, licence-cleared manifests and record their revision and checksums. Public visibility alone never grants training rights.

## Run the unified workspace

The canonical product is now the **Next.js frontend in `frontend/` and modular FastAPI API in `backend/app/`**. The data factory, native model research, evaluations, and earlier prototypes are preserved. Start here:

- [Local and Docker setup](docs/WORKSPACE_SETUP.md)
- [Implemented capabilities and remaining work](docs/IMPLEMENTATION_STATUS.md)
- [Workspace architecture](docs/WORKSPACE_ARCHITECTURE.md)
- [Validation evidence and limits](docs/VALIDATION.md)
- [API reference](docs/api.md)
- [Optional agent harness: setup, approvals and worker operation](docs/AGENT_OPERATIONS.md)
- [Agent evaluation tasks and measurement boundaries](evals/agent/README.md)

Select **Create a Free account** on the sign-in screen and review the signup notice. No invitation is required. Lab and enterprise owners can issue invitations from **Free · Workspaces**. Sign in with the recipient email and enter the code on that page to join.

Operators can provision a workspace for an existing owner after applying migrations:

```sh
docker compose exec backend python -m scripts.provision_workspace laboratory --name "Optics lab" --owner-email owner@example.org --seats 10
```

Laboratories start at ten seats and enterprises at five. The operator sets public registration capacity with `MEDHA_MAX_USERS` (default 100) and can stop new signups with `MEDHA_REGISTRATION_ENABLED=false`.

In **Research** chat, ask a question about an uploaded project file or enable **Web sources** for public evidence. Select a numbered citation to open its source card. Private file cards open the exact cited passage. Research can return excerpts without a model. Model-written chat requires an operator-configured native checkpoint, Ollama service or compatible endpoint. Research files, scholarly collections, reports, approved calculations and the Studio template also work without a language model.

The optional agent harness adds budgeted model routing, durable background runs,
owner-approved tools, isolated execution, context management and version-bound
verification. Its flags default off. Enable it only after configuring model/tool
allowances and running the relevant worker-host gates. Deterministic fixture
evaluations measure the harness; real-model capability remains a separate result.

Open **Account settings** from the workspace sidebar to set response preferences, view your subscription, export saved chats, or opt in to contributing your own future personal messages to the private data pool. Sidebar search covers saved conversation titles and message contents. Hosted billing configuration is documented in [.env.example](.env.example).

Open **Project library** in the sidebar to upload images and documents, preview or download originals, and find generated documents, charts and reports. Use **Plugins** inside a project to enable Chart maker, Document writer or Image generator. A chat reply can be saved as Markdown with **Save to library**. To enable prompt-based images, configure `MEDHA_IMAGE_GENERATION_URL` for a self-hosted image service with the AUTOMATIC1111 API enabled.

Open **App Factory** to describe an application, select platforms, and review the CTO's plan. After approval, specialists develop the project concurrently. The workspace shows their assignments, private source patches, test results and verified builds. Model profiles, budgets and worker setup are described in [App Factory operations](docs/APP_FACTORY.md).

The original vision below remains the destination. The implementation status document distinguishes tested software from unperformed training, scientific validation, and infrastructure work.

---

## The ambition

Imagine asking Medha to investigate a new battery material, compare competing turbine designs, develop a jet-engine concept, explore a semiconductor architecture, or build a complete research application.

Medha should not stop at giving a textual explanation. Its long-term goal is to help carry out the work:

1. Understand the objective, constraints, and success criteria.
2. Review prior research, standards, and existing designs.
3. Identify unknowns, assumptions, and promising approaches.
4. Form hypotheses and propose a reproducible research or design plan.
5. Create the required models, code, calculations, and simulations.
6. Run permitted computational experiments and analyse the results.
7. Compare alternatives, quantify uncertainty, and identify failures.
8. Improve the design or experiment iteratively.
9. Produce reviewable artifacts, technical reports, test results, and provenance.

The system must show its work. Important conclusions should be traceable to sources, equations, input data, simulation settings, code versions, and measured results.

## What Medha is being built to do

### 1. Scientific research and discovery

Medha should support the scientific process from question to evidence.

Planned capabilities:

- Search and organise academic literature, patents, technical standards, and datasets.
- Read and compare research papers, including methods, assumptions, results, and limitations.
- Identify research gaps, competing explanations, and unanswered questions.
- Generate testable hypotheses and propose experiments that could distinguish between them.
- Design experimental protocols, control groups, variables, measurements, and analysis plans.
- Analyse datasets, perform statistical tests, create visualisations, and quantify uncertainty.
- Maintain a reproducible research notebook with references, code, data lineage, and experiment history.
- Draft literature reviews, research proposals, lab reports, and technical publications for human review.

**The objective:** Medha should help researchers think more clearly, investigate faster, and produce stronger, reproducible research — not fabricate discoveries or replace scientific judgement.

### 2. Experiment design and execution

Medha should eventually become an experiment-design and experiment-analysis environment.

A researcher should be able to describe a question and receive a structured experimental plan containing:

- Research question and hypothesis.
- Independent, dependent, and controlled variables.
- Required materials, instruments, and datasets.
- Experimental procedure and control conditions.
- Sample-size rationale and measurement plan.
- Safety considerations and approval requirements.
- Analysis code, statistical methods, and expected result formats.
- Reproducibility checklist and experiment log.

The first practical focus should be **computational experiments**: simulations, numerical models, parameter sweeps, optimisation, and analysis of supplied datasets.

Physical laboratory execution is a later capability. It would require compatible instruments or robotics, validated device drivers, calibration, laboratory access, institutional approvals, and human supervision. Medha must never claim that a physical experiment was performed when it only generated a plan or simulation.

### 3. Engineering design and development

Medha should grow into a cross-disciplinary engineering design environment. It should help users move from requirements and first-principles calculations to models, candidate designs, simulations, and engineering documentation.

#### Aerospace, aircraft, and propulsion

Long-term areas of work:

- Aircraft mission requirements, configuration studies, and preliminary sizing.
- Aerodynamics, wing and airframe design, stability, and control analysis.
- Structural loads, materials selection, fatigue, and weight optimisation.
- Jet-engine cycle analysis and thermodynamic performance modelling.
- Compressor, combustor, turbine, nozzle, cooling, and propulsion-system studies.
- CFD and finite-element simulation workflows.
- Performance trade-offs, design optimisation, and engineering reports.

Medha should be able to create and revise candidate designs, prepare simulation inputs, interpret validated solver results, and explain trade-offs. It must not represent an unverified conceptual design as flight-ready or safe to manufacture.

#### Semiconductors and chip engineering

Long-term areas of work:

- Semiconductor device and material research.
- Transistor and memory-cell concept exploration.
- Digital architecture and processor design.
- RTL generation, testbench creation, and functional verification.
- Logic synthesis and physical-design workflow assistance.
- Power, performance, and area (PPA) analysis.
- Thermal, interconnect, reliability, and manufacturing-constraint studies.
- Design-space exploration and documentation.

Medha should eventually connect research reasoning with established electronic-design-automation (EDA) tools. Generated RTL, layouts, and device concepts must pass independent verification and technology-specific design-rule checks before being treated as valid engineering outputs.

#### Other engineering disciplines

The architecture should support future specialist work in:

- Robotics, control systems, and autonomous systems.
- Materials science, metallurgy, and advanced manufacturing.
- Energy systems, batteries, power electronics, and renewables.
- Mechanical, civil, electrical, and chemical engineering.
- Space systems, orbital mechanics, satellites, and mission design.
- Quantum technologies and other emerging fields.

These are long-term research domains, not a claim that Medha already has validated expertise in every discipline.

### 4. Build complete software and applications from scratch

Medha should also become a software creation system. A user should be able to describe an application or technical tool in natural language and work with Medha to build it from an empty project to a tested, deployable product.

Planned workflow:

1. Clarify the users, requirements, features, and constraints.
2. Propose architecture, data models, APIs, and user flows.
3. Create the project structure and complete source files.
4. Build frontend, backend, database, and integrations.
5. Install dependencies in a controlled environment.
6. Run tests, inspect errors, debug, and revise the implementation.
7. Provide a live preview and explain how the application works.
8. Prepare deployment configuration, documentation, and release checks.

Planned capabilities include:

- Full-stack web applications and APIs.
- Data science and research software.
- Scientific calculators, dashboards, and simulation frontends.
- Developer tools, automation, and internal laboratory applications.
- Mobile and desktop application foundations as the platform matures.
- Codebase understanding, refactoring, debugging, test generation, and documentation.

Code execution must take place in isolated, resource-limited sandboxes — never directly inside the main application server. Users must be able to inspect and approve consequential actions, dependencies, and deployment steps.

### 5. A reasoning and tool-using research agent

Medha should coordinate multi-step work rather than rely on one model response.

The future agent system should be able to:

- Turn broad goals into a transparent plan and manageable tasks.
- Select suitable models, data sources, and specialist tools.
- Write and run code in controlled environments.
- Call numerical solvers, simulators, databases, and design tools through validated interfaces.
- Inspect outputs, detect errors, and retry with reasoned changes.
- Keep a project memory of decisions, sources, experiments, and results.
- Ask the user for approval when actions are costly, risky, irreversible, or outside granted permissions.

Each workflow should have visible steps, logs, tool outputs, and a clear distinction between proposed, simulated, tested, and physically verified results.

### 6. Develop Medha's own AI models

Medha's model strategy is to develop its own language models and model capabilities from the ground up, reducing long-term dependence on external AI providers.

The model research programme should progress through evidence-based stages:

1. Improve the existing from-scratch Transformer experiment.
2. Build a subword tokenizer and reproducible data pipeline.
3. Establish reliable decoder-only Transformer pretraining.
4. Introduce dataset quality controls, provenance, deduplication, and licensing records.
5. Build held-out evaluations, checkpoints, experiment tracking, and model cards.
6. Explore instruction tuning, tool use, long-context reasoning, and research-domain capabilities.
7. Investigate multimodal models for text, code, diagrams, images, tables, and scientific data.
8. Scale compute and model size only when measured progress justifies the expense.

A small prototype is a starting point for research, not a competitive foundation model. Medha-trained models should become primary only when they meet task-specific quality, reliability, and safety thresholds. During development, model adapters may be used for controlled comparisons or temporary baselines without changing the long-term objective of building Medha's own models.

---

## The Medha research loop

This is the central product concept.

```text
IDEA / RESEARCH QUESTION
          |
          v
Understand objectives and constraints
          |
          v
Literature, data and prior-art discovery
          |
          v
Hypotheses and candidate approaches
          |
          v
Experiment or engineering plan
          |
          v
Models, code, calculations and designs
          |
          v
Simulation / computational experiment
          |
          v
Results, verification and uncertainty analysis
          |
          v
Compare, learn and improve
          |
          v
Reproducible report and reviewable artifacts
          |
          +----------> Iterate
```

Medha should preserve the full chain: the original question, assumptions, source material, design versions, code commits, input data, environment, simulation settings, outputs, analysis, and human approvals.

## Product pillars

| Pillar | Purpose |
|---|---|
| **Medha Research** | Scientific discovery, literature analysis, hypotheses, experiment planning, data analysis, and research reports. |
| **Medha Engineering** | Aircraft, propulsion, semiconductors, materials, robotics, energy, and other engineering design workflows. |
| **Medha Studio** | Build complete applications, research tools, simulations, and software projects from scratch. |
| **Medha Model Lab** | Train, evaluate, and improve Medha's own models, tokenizers, and inference systems. |

All pillars should share common foundations: projects, files, structured knowledge, retrieval, tool execution, model access, experiment tracking, and verification.

## Technical direction

The initial system should be a modular platform that a solo developer can build and maintain. It should not begin as a large collection of microservices. Separate services can be introduced when scaling, security, or compute requirements genuinely demand them.

| Layer | Intended direction |
|---|---|
| User interface | Next.js, React, TypeScript |
| Application API | Python and FastAPI |
| Primary database | PostgreSQL |
| Knowledge retrieval | PostgreSQL full-text search and pgvector; add reranking when justified |
| File storage | Private S3-compatible object storage |
| Background execution | Redis-backed queue and dedicated workers |
| Model research | PyTorch |
| Model gateway | Versioned adapters for Medha models and controlled baseline models |
| Compute sandbox | Isolated, resource-limited execution workers |
| Scientific tools | Validated integrations with numerical, statistical, CAD, CAE, CFD, and EDA tools |
| Deployment | Docker-based deployment, then orchestration as required |
| Quality | Automated tests, domain benchmarks, provenance, observability, and security reviews |

The model gateway, tool registry, and workflow engine should be independent of any single model provider. The platform should be capable of using a specialised model or deterministic tool for a task when that is more reliable than a general-purpose language model.

## Trust, verification, and safety

A research and engineering system must earn trust through evidence and validation.

- **Evidence traceability:** Important claims should link to sources, data, or calculations.
- **Reproducibility:** Preserve code versions, model versions, datasets, configuration, and experiment settings.
- **Independent validation:** Use tests, reference calculations, established solvers, and domain-specific checks.
- **Uncertainty:** State assumptions, confidence limits, missing inputs, and unresolved questions.
- **Human review:** Require qualified human approval for consequential scientific, physical, industrial, and safety-critical decisions.
- **No false completion claims:** Clearly label a proposal, generated design, simulation, bench test, and physical experiment as different evidence levels.
- **Sandboxing:** Run generated code and external tools with limited permissions, compute, network, and filesystem access.
- **Data protection:** Keep private research and customer uploads isolated; do not use customer content for model training by default.
- **Responsible datasets:** Respect copyright, licences, research ethics, privacy, and data-use restrictions.

Medha is intended to support researchers and engineers, not to certify aircraft, engines, chips, medical systems, industrial equipment, or other safety-critical products.

## Roadmap

This roadmap is directional. Each phase should have working demonstrations, tests, and acceptance criteria before the project expands further.

### Phase 0 — Consolidate the foundation

- Consolidate the active application implementation.
- Separate product code from experimental model-training code.
- Establish local setup, configuration, and continuous integration.
- Verify backend tests, frontend build, database migrations, and real inference.
- Establish project, file, conversation, and user-permission foundations.

### Phase 1 — Build a serious research workspace

- Add scholarly-source connectors and reliable metadata normalisation.
- Support research collections, saved searches, and paper comparison.
- Ingest user documents with page and section references.
- Build hybrid retrieval and evidence-linked answers.
- Add source verification and research project memory.

### Phase 2 — Research planning and data analysis

- Build hypothesis and experiment-plan generation.
- Add structured experiment notebooks and reproducibility records.
- Support CSV and scientific dataset analysis with Python in a sandbox.
- Generate statistical analyses, plots, and technical reports.
- Establish a human-reviewed benchmark for research quality.

### Phase 3 — Medha Studio: build software from scratch

- Turn natural-language requirements into project plans.
- Generate complete multi-file application codebases.
- Add isolated build, test, debug, and preview workflows.
- Add project versioning, file editing, and deployment preparation.
- Verify generated applications with automated tests and security checks.

### Phase 4 — Computational experiments and simulation

- Build a tool registry and workflow engine.
- Add validated numerical computation and parameter sweeps.
- Integrate selected open and commercial scientific solvers where licensing permits.
- Track simulation inputs, versions, logs, and outputs.
- Add optimisation, sensitivity analysis, and uncertainty workflows.

### Phase 5 — Engineering design studios

Start with focused, testable engineering modules rather than attempting every discipline at once.

- Materials and mechanical-property intelligence.
- Aircraft conceptual design and performance estimation.
- Thermodynamic cycle and propulsion-system modelling.
- Semiconductor architecture and RTL design assistance.
- CAD/CAE/CFD/EDA integration and design verification.
- Domain-specific benchmarks and qualified human review.

### Phase 6 — Medha Model Lab

- Build a licensed and documented training-data pipeline.
- Improve the tokenizer and from-scratch Transformer implementation.
- Establish reproducible pretraining, evaluation, and checkpoint recovery.
- Explore instruction tuning, tool use, and longer context.
- Compare Medha models against relevant baselines and publish model cards.
- Scale training and inference only when resources and measured capability support it.

### Phase 7 — Connected laboratories and global deployment

- Explore instrument and laboratory automation through validated connectors.
- Require physical safety interlocks, calibration, permissions, and human supervision.
- Harden identity, access control, rate limits, backups, monitoring, and incident response.
- Add regional infrastructure and configurable data-residency controls.
- Pilot with research groups, engineering teams, and R&D institutions.

---

## How progress should be measured

Medha should be judged on the quality of work it helps users complete — not only on how fluent its responses sound.

| Area | Example measurements |
|---|---|
| Research | Retrieval recall, source relevance, citation correctness, evidence coverage |
| Scientific reasoning | Hypothesis quality, reproducibility, statistical correctness, uncertainty calibration |
| Experiment workflows | Protocol completeness, traceability, repeatability, analysis accuracy |
| Engineering | Constraint satisfaction, solver agreement, design-rule checks, independent review outcomes |
| Software creation | Build success, test pass rate, defect rate, security checks, deployability |
| Models | Held-out loss, task performance, tool-use success, latency, memory, cost |
| Platform | Reliability, privacy isolation, access-control correctness, recovery time |

Targets should be set after establishing baselines for each domain. A model or workflow should not be promoted simply because it is newer; it must demonstrate measurable improvement without unacceptable regressions.

## Development principles

1. **Research before rhetoric:** Make claims only when the evidence supports them.
2. **Build, test, improve:** Go beyond generating plans; create working artifacts and evaluate them.
3. **First principles and tools:** Combine reasoning with equations, code, data, simulation, and specialist software.
4. **Reproducibility by default:** Make it possible to inspect and repeat important work.
5. **Modular development:** Keep research, engineering, software creation, and model training independently testable.
6. **Safety and human responsibility:** Never confuse AI output with professional certification or physical validation.
7. **Long-term independence:** Develop Medha's own models and infrastructure through measurable milestones.
8. **Global research community:** Design for researchers across countries, disciplines, and institutions.

## Current project status

Medha now has a consolidated research workspace and narrow reproducible computation workflows. See the [implementation status](docs/IMPLEMENTATION_STATUS.md) for the tested scope and its evidence. The native 1B training pipeline and 1T architecture are research infrastructure, not trained or validated foundation models. Full autonomous scientific research, validated aircraft and chip design, commercial solver integration, physical laboratory execution, and global operation remain future milestones.

The next research gates are a rights-approved corpus, measured 1B training on real hardware, held-out capability evaluation, and expert-reviewed end-to-end research demonstrations.

---

**Medha AI — Discover. Hypothesise. Design. Experiment. Build.**


## Deep-tech training corpus

Medha maintains a rights-aware textbook acquisition kit for scientific and engineering learning material. It is intended for textbooks and teaching resources — not an indiscriminate dump of general web articles.

- [Deep-tech book corpus acquisition kit](datasets/deeptech_books_v0_1/README.md)
- [Curated title catalogue](datasets/deeptech_books_v0_1/catalog.csv)
- [Licence and provenance policy](datasets/deeptech_books_v0_1/LICENSE_POLICY.md)
- [Bounded downloader and ZIP builder](datasets/deeptech_books_v0_1/download_books.py)
- [Dots training instructions](datasets/deeptech_books_v0_1/DOTS_TRAINING_INSTRUCTIONS.md)

The initial catalogue is a starter, not a 100,000-book corpus. Book files are fetched in controlled batches after source and licence checks. Large binary archives belong in dataset storage rather than normal Git history. Non-commercial, no-derivatives, unclear and unreviewed rights are excluded from the default training set.
