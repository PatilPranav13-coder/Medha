# Medha AI

**An independent AI research and intelligence platform — built to help people discover, understand, and advance knowledge.**

Medha's long-term ambition is to become a capable, reliable AI platform for scientific research, education, programming, and engineering. It is being developed with a research-first strategy, a commitment to developing its own language models from the ground up, and an architecture designed for a global user base.

> **Vision:** Build an AI system that does more than generate answers: it helps researchers investigate questions, examine evidence, work with technical information, run validated tools, and turn ideas into reproducible outcomes.

---

## Project status

Medha is an active development project. The repository contains experimental model-training work and application prototypes. Some planned capabilities described below are goals, not completed product features.

The current application foundation is being consolidated. Model research and product development are treated as related but separate workstreams so that experiments do not destabilise the research platform.

## Mission and goals

### 1. Build a research-first AI platform

Medha's first product priority is to support researchers, universities, postgraduate students, and R&D teams.

Goals:

- Discover and organise relevant scholarly literature.
- Help users read, understand, and compare research papers.
- Extract claims, methods, measurements, and limitations from documents.
- Generate literature reviews and technical reports grounded in traceable sources.
- Identify disagreements, unanswered questions, and potential research gaps.
- Preserve research projects, notes, references, and user-controlled context.
- Make it easy to verify where each important statement came from.

### 2. Develop Medha's own language models

Medha aims to develop proprietary model weights, training data pipelines, evaluation methods, and inference capabilities rather than depending permanently on third-party AI APIs.

The model programme will progress through measurable research stages:

1. Improve the existing from-scratch Transformer experiment.
2. Develop a subword tokenizer and reproducible data pipeline.
3. Establish a decoder-only Transformer baseline and reliable pretraining workflow.
4. Build validation, benchmark, checkpoint, and experiment-tracking systems.
5. Explore instruction tuning and research-domain adaptation.
6. Investigate long-context learning, inference efficiency, and multimodal capabilities.
7. Scale model training as data quality, research results, compute, and resources justify it.

Training a competitive foundation model is a long-term R&D objective. Early Medha models are experiments and should not be represented as equivalent to established commercial models.

### 3. Build trustworthy research intelligence

Medha should distinguish evidence from interpretation and uncertainty.

Goals:

- Retrieve information from scholarly and other reputable sources.
- Preserve bibliographic metadata and source provenance.
- Provide citations that resolve to real documents or records.
- Link claims to relevant passages, pages, tables, or figures when available.
- Identify unsupported statements and conflicting evidence.
- Clearly communicate missing information and limitations.
- Avoid fabricated papers, authors, identifiers, quotations, and results.

### 4. Create an engineering intelligence platform

The broader vision includes specialist tools for technical and scientific work.

Planned areas include:

- Materials intelligence: compare materials by composition, mechanical, thermal, electrical, and chemical properties.
- Engineering calculations: perform deterministic calculations with explicit units, assumptions, and validation.
- Simulation support: prepare models, parameters, boundary conditions, and simulation workflows.
- Optimisation: evaluate alternatives against measurable constraints.
- Aerospace and space research: support orbital mechanics, satellite conjunction analysis, trajectory studies, and mission engineering.
- Software engineering: understand codebases, generate code, debug, test, and document projects.

AI-generated engineering advice must be distinguished from validated numerical computation or independently verified simulation results.

### 5. Build useful AI agents and tools

Medha should eventually be able to carry out controlled, multi-step workflows instead of only describing them.

Planned capabilities:

- Research planning and subtask generation.
- Academic search and document retrieval.
- Structured data extraction and analysis.
- Code generation and controlled test execution.
- Report and bibliography generation.
- User-approved tool execution with clear permissions and audit trails.

Agents must operate with least-privilege access, explicit execution boundaries, and user approval for consequential actions.

### 6. Serve users globally

Medha is intended for a global research community.

Infrastructure goals:

- Global web access and reliable availability.
- A modular deployment that can expand to additional regions.
- Region-aware storage and data handling where customer requirements demand it.
- Secure authentication and workspace-level access controls.
- Encrypted storage, backups, monitoring, and incident-response processes.
- Efficient model serving and background document processing.

Global access does not mean that every customer's private data should be replicated globally. Data location and residency should be explicit and configurable.

---

## Product pillars

| Pillar | Purpose |
|---|---|
| **Medha Research** | Scholarly discovery, paper analysis, literature reviews, evidence extraction, and research reports. |
| **Medha Model Lab** | Tokenizers, model architecture, pretraining, fine-tuning research, evaluation, and inference optimisation. |
| **Medha Engineering** | Materials intelligence, calculations, simulation workflows, optimisation, and specialist technical tools. |

These pillars should share common foundations such as identity, projects, document processing, retrieval, model access, and evaluation.

## Planned research workflows

The first flagship workflow is:

**Research question → paper discovery → evidence extraction → comparison → synthesis → cited report**

A researcher should be able to:

1. Describe a research question.
2. Break it into searchable subtopics.
3. Discover and organise relevant papers.
4. Upload or retrieve accessible full-text documents.
5. Extract methods, data, results, and limitations.
6. Compare findings across sources.
7. Review contradictions and research gaps.
8. Generate a report with traceable references.
9. Save the work in a persistent research project.

Other planned workflows include single-paper analysis, paper comparison, evidence tables, technical data extraction, research-note management, and research project memory.

## Technical direction

The intended architecture is a modular application that can scale without creating unnecessary operational complexity during early development.

| Layer | Intended direction |
|---|---|
| Frontend | Next.js, React, TypeScript |
| Backend API | Python and FastAPI |
| Primary database | PostgreSQL |
| Retrieval | PostgreSQL full-text search and pgvector |
| File storage | Private S3-compatible object storage |
| Background work | Redis-backed queue and workers |
| Model research | PyTorch |
| Model serving | Dedicated inference service; evaluate vLLM as models mature |
| Deployment | Docker-based deployment, then orchestration when justified |
| Quality | Automated tests, model evaluations, observability, and security checks |

The application should remain model-agnostic. A model gateway will allow Medha to use different models for different tasks during development and eventually prioritise Medha-trained models as they demonstrate sufficient quality.

## Roadmap

The roadmap is directional. Work should advance when the previous stage meets its acceptance criteria, not simply because a milestone has been listed.

### Phase 0 — Consolidate the foundation

- Consolidate the active application implementation.
- Keep the research application separate from experimental model-training code.
- Establish repeatable local setup and environment configuration.
- Run backend tests, frontend lint/build, and real inference smoke tests.
- Establish continuous integration and clear contribution guidelines.

### Phase 1 — Research infrastructure

- Add academic-source connector interfaces.
- Integrate scholarly discovery sources such as OpenAlex, Semantic Scholar, and Crossref.
- Normalise paper metadata and deduplicate records.
- Add research collections, saved searches, and bibliography export.
- Preserve provider identifiers, source URLs, and retrieval timestamps.

### Phase 2 — Document intelligence

- Add private object storage.
- Build background document ingestion and indexing.
- Preserve page, section, table, and figure references where possible.
- Implement hybrid keyword and vector retrieval.
- Add evidence-linked answers and citation validation.

### Phase 3 — Medha Research

- Build research planning and paper discovery workflows.
- Implement paper reading and comparison.
- Extract experimental methods, metrics, and findings.
- Generate literature reviews and cited technical reports.
- Create a human-reviewed research evaluation benchmark.

### Phase 4 — Medha Model Lab

- Improve the from-scratch Transformer experiment.
- Train a tokenizer on appropriately licensed data.
- Build dataset provenance, filtering, deduplication, and documentation.
- Implement reproducible pretraining and checkpoint recovery.
- Add held-out evaluation, instruction tuning experiments, and model cards.
- Measure quality, throughput, memory, and training cost.

### Phase 5 — Engineering intelligence and agents

- Build materials and technical knowledge modules.
- Integrate verified calculation tools.
- Develop controlled simulation and optimisation workflows.
- Add user-approved agent execution.
- Add code execution only in isolated, resource-limited sandboxes.

### Phase 6 — Global production readiness

- Harden authentication, sessions, permissions, and rate limits.
- Add distributed monitoring, backups, secret rotation, and incident response.
- Design regional deployment and data-residency controls.
- Conduct security, privacy, and reliability reviews.
- Pilot with researchers and R&D users before broader release.

## Research data, licensing, and privacy principles

Medha should be developed with respect for research integrity, intellectual property, and user confidentiality.

- Use training data only when its licence and permissions allow the intended use.
- Track source, licence, provenance, collection date, and processing history for datasets.
- Do not assume that scholarly metadata rights imply permission to train on full-text papers.
- Treat customer uploads, unpublished manuscripts, and private research data as private workspace content.
- Exclude customer content from model training by default.
- Require a separate, informed opt-in before any customer data is considered for model improvement.
- Support deletion and retention controls appropriate to the service.
- Treat retrieved web content and uploaded documents as untrusted input.
- Never execute uploaded files or model-generated code in the application process.

## Quality and evaluation principles

Medha's progress should be measured, not described only through feature lists.

Important evaluation areas:

- Research retrieval recall and precision.
- Citation correctness and claim-to-source support.
- Faithfulness to supplied evidence.
- Accuracy of extracted tables and experimental data.
- Mathematical and engineering calculation verification.
- Coding correctness and test pass rates.
- Long-context retrieval and memory quality.
- Latency, throughput, reliability, and infrastructure cost.
- Privacy isolation and security testing.

A new model or feature should not become the default merely because it is newer. It should demonstrate measurable improvement on relevant evaluations without unacceptable regressions.

## Development principles

1. **Evidence over confidence:** Communicate what is known, uncertain, or unsupported.
2. **Reproducibility:** Record datasets, configurations, experiments, and evaluation results.
3. **Modularity:** Keep model research, application services, and specialist tools logically separated.
4. **Security by design:** Protect user data and constrain tool permissions.
5. **Incremental execution:** Build a working product before expanding into every long-term capability.
6. **Open to research:** Evaluate new architectures and techniques using transparent benchmarks.
7. **User control:** Give users control over their documents, memory, and research workspaces.

## Current limitations

This repository is under active development. The roadmap above describes intended goals, not a claim that every capability is already implemented.

Before relying on Medha for consequential research or engineering decisions, users must independently verify its outputs, calculations, source material, and assumptions.

## Contributing and development

The project is being developed incrementally. Contributions should include a clear problem statement, reproducible steps, tests where practical, and notes about data licensing or security implications when relevant.

See the repository's development documentation and environment example for setup details as those files are consolidated.

---

**Medha AI — Research deeply. Think rigorously. Build responsibly.**
