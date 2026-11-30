# Medha 1T — execution plan

- **Status reviewed:** 2026-11-29
- **Architecture branch:** `feat/medha-1t-from-scratch`
- **Integration branch:** `integration/medha-research-stability`
- **Purpose:** Turn the verified dense 1T architecture design into a reproducible, distributed-training research programme. This document is a plan, not a claim that training infrastructure or trained 1T weights exist.

---

## 1. Verified current state

The [local native training run](TRAINING_PILOT.md) records the configuration, data, checkpoint and validation measurements obtained with the tiny CPU preset. The [engineering evaluation](../evals/engineering/README.md) adds checks for units, uncertainty, missing inputs and conclusions that require specific evidence.

### Priorities for scientific and engineering quality

| Gap | Next experiment | Evidence to keep |
|---|---|---|
| Corpus coverage | Inventory approved tokens by discipline, language, source, licence and document family. Include reproducible methods, assumptions and negative results alongside solved problems. Keep related editions and problem variants in the same split. | Source manifest, actual token counts after tokenization, duplicate clusters, and a private test set with independent reviewers. |
| Research reasoning | Ask the same checkpoints to interpret conflicting observations, identify missing controls and produce a numerical answer with units. For literature synthesis, have reviewers judge whether each cited passage actually supports the claim. | Per-sector denominators, value/unit errors, unsupported claims and cases where abstention was correct. |
| Engineering verification | Compare one representative workflow per sector with an independent reference calculation, measurement or validated solver. Include out-of-range inputs and record the model's assumptions. | Input and software versions, reference values with tolerance, failed checks and a replayable record. |
| Training scale | Measure throughput, peak memory and restart fidelity at small scale, then run the existing 1B CUDA pilot. Before a 1T allocation, demonstrate sharded initialization, equivalent gradient updates and distributed checkpoint recovery on the intended runtime. | Global tokens per optimizer step, held-out loss, sector scores, checkpoint hashes, throughput and measured hardware cost. |

Set the eventual token budget from measured pilots and available compute. Hoffmann et al. measured the interaction between dataset size and parameter count across hundreds of runs. Their results motivate measuring both as Medha scales. [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)

### The 1T architecture exists as a tested design

`medha_local_llm/research_1t.py` constructs the real Medha module on PyTorch's metadata-only device and counts unique parameter tensors without allocating them.

| Item | Current design |
|---|---:|
| Unique parameters | 1,001,103,584,256 |
| Model type | Dense decoder-only Transformer |
| Decoder blocks | 128 |
| Hidden width | 27,648 |
| Query / key-value heads | 216 / 24 |
| Head dimension | 128 |
| SwiGLU width | 73,728 |
| Vocabulary | 32,768 |
| Configured context | 4,096 tokens |
| Input/output embeddings | Tied logically |
| BF16 weight storage alone | About 2.002 TB decimal |

The 1T architecture tests pass in the current branch CI run. The design is not an MoE: all dense model parameters participate in each forward pass.

### What does not exist yet

- No trained 1T checkpoint or model weights.
- A full-scale GPU run of the experimental FSDP2 trainer is pending. [Trainer, cluster smoke test and recovery procedure](FULL_PARAMETER_TRAINING.md)
- No validated tensor-parallel / pipeline-parallel / FSDP composition for this model.
- No measured multi-node throughput, memory peak, convergence or training cost.
- No production inference deployment for this model.

The model card and `docs/MEDHA_1T_RESEARCH.md` correctly describe the current state as architecture and capacity-estimate only.

### The 1B path is the practical training precursor

The parent branch `feat/medha-1b-from-scratch` contributes:

- A 1,006,751,232-parameter native research preset.
- Byte-level BPE tokenizer.
- Rights-aware JSONL-to-token-stream preparation.
- SHA-256-verified train and validation streams.
- A single-CUDA-GPU trainer with gradient accumulation, optional BF16, activation checkpointing, AdamW, validation loss, checkpoint resume and model-only export.
- A tiny CPU preset for end-to-end pipeline tests.

The 1B preset also has no trained weights. Its actual 1B training mode requires CUDA and is not a distributed trainer. The tiny CPU training/resume tests passing do not prove that the 1B model has trained successfully.

### Current CI state

At the inspected 1T commit:

- Backend tests: 75 passed.
- Model / tokenizer / 1B / 1T tests: 22 passed.
- Web-search tests: 18 passed.
- Safety and red-team suites: 7 and 5 passed.
- Capability suite: 15 tests run, 11 failures.

The older 1T workflow failed at the JavaScript subprocess checks, before lint, dependency audit, the secret scan, Compose validation or the image build. The integration branch reproduced Node startup failure under the 256 MiB address-space cap and switched JavaScript to a Docker worker with the same nominal RAM-and-swap budget, no network or host mounts, and no host-runtime fallback. Local fixture checks pass except for three explicitly skipped Docker tests; the PR workflow runs these without skips. See the [technical audit](MEDHA_TECHNICAL_AUDIT.md) for exact scope and test results.

---

## 2. Physical constraints of the 1T design

These numbers are planning floors, not a cluster specification.

- BF16 weights alone: approximately **2.002 TB decimal**.
- A basic FP32 AdamW training-state estimate of weights + gradients + two optimizer moments is approximately **16 TB decimal aggregate**, before activations, logits, temporary buffers, communication buffers, all-gathers, fragmentation and spare capacity.
- For one active sequence at the configured 4,096 context, a BF16 KV-cache estimate is approximately **6 GiB**:

  `2 × 128 layers × 4,096 tokens × 24 KV heads × 128 head dimension × 2 bytes`

  This excludes runtime overhead and additional concurrent sequences.

The 1T capacity script demonstrates one hypothetical layout (TP=8, PP=16, FSDP shard=8; 1,024 ranks). Its memory calculation is an idealised lower bound and explicitly returns `peak_memory_not_validated` when it does not reject a layout. It is not evidence that 1,024 GPUs are sufficient or available.

The current 4,096-token context is a fixed baseline, not a finished research context strategy. Increasing context affects training activations, attention compute and serving KV cache. Do not increase it until a baseline is trained and measured.

---

## 3. Development strategy

**Keep the 1T architecture as the long-term dense-from-scratch target. Prove the complete training system at smaller scale first.**

Do not convert the 1B checkpoint into the 1T model: the 1T design is specified as a separate random-initialisation architecture. Use the 1B track as a control and a way to validate data, optimisation, checkpointing and evaluation. The 1T model should be initialised from random weights only after the distributed system is correct.

Do not build a distributed runtime from scratch if an established framework can safely carry the work. Evaluate PyTorch's DTensor / FSDP2 / tensor-parallel / pipeline-parallel APIs and TorchTitan as the reference training platform. Pin a tested PyTorch and TorchTitan revision: the PyTorch tensor-parallel APIs are documented as experimental and `torch.distributed.pipelining` is documented as alpha / under active development.

References:
- PyTorch distributed overview: https://docs.pytorch.org/tutorials/beginner/dist_overview.html
- PyTorch tensor parallelism: https://docs.pytorch.org/docs/stable/distributed.tensor.parallel
- PyTorch FSDP2: https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html
- PyTorch pipeline parallelism: https://docs.pytorch.org/docs/stable/distributed.pipelining.html
- Distributed Checkpoint: https://docs.pytorch.org/docs/stable/distributed.checkpoint.html
- TorchTitan: https://github.com/pytorch/torchtitan

---

## 4. Work packages and stage gates

### WP0 — Branch and CI stabilisation

**Tasks**

1. Keep `main` as the public integration branch; do not merge this feature branch directly while it is divergent.
2. Create an integration branch from the latest `main`, then selectively rebase/cherry-pick the 1B/1T model work. Preserve the latest README, deep-tech corpus kit, data factory and application changes.
3. Repair the Node sandbox resource-limit failure. Add a Node-specific resource budget and a CI smoke test that proves the JavaScript checker works under that budget.
4. Run the full CI sequence: all tests, Ruff, dependency audit, secret scan, Compose validation and image build.
5. Keep model checkpoints, datasets, credentials and environment files outside Git.

**Gate**

- The integration branch is based on current `main`.
- All CI steps run to completion and pass.
- The 1T parameter-count and topology tests remain green.
- No trained-weight or dataset binary is accidentally committed.

### WP1 — Research evaluation baseline

**Tasks**

1. Keep the existing 210-task suite, but repair its infrastructure failures first.
2. Expand a separate scientific evaluation set with independently checked tasks in mathematics, physics, AI/ML, quantum, semiconductors, aerospace, materials, programming and research synthesis.
3. Store task prompts, reference answers, checkers and hidden test data separately from training corpora.
4. Add exact numerical tolerances, units, symbolic checks, citation-to-source validation and reproducible code execution where suitable.
5. Record model version, prompt, decoding settings, test revision, hardware, latency and cost for every run.
6. Run the same fixed tasks against the 1B model and selected external baselines. Keep results blinded for human preference review when scoring open-ended outputs.

**Gate**

- Every task has a documented source or author, expected evidence and scoring method.
- Evaluation data is sealed from all training and SFT data.
- Reports are reproducible from a pinned model and benchmark revision.
- Capability claims are based on actual model runs, not the stub or reference-answer tests.

### WP2 — Rights-cleared scientific corpus

**Tasks**

1. Extend the existing Medha dataset registry for textbooks, academic papers, mathematics, verified code, experimental datasets and engineering project records.
2. Require source URL, immutable revision/edition, licence, attribution, rights status, retrieval date, file hash, language, subject tags and transformation version.
3. Keep CC BY / CC0 / other approved content separate from conditional, share-alike, non-commercial, no-derivatives and unreviewed sources.
4. Add layout-aware PDF extraction that retains book, chapter, section, page, equation, table and figure provenance.
5. Stratify tokenizer training samples across domains; do not depend on the first documents in a directory to represent the full domain mix.
6. Deduplicate by document and passage; keep entire books, editions, research-paper families and problem families within the same split.
7. Maintain distinct data products: pretraining, SFT, preference and sealed evaluation.
8. Create a held-out scientific corpus that is not used in tokenizer learning, training or tuning.

**Gate**

- Every trainable record has approved use status and complete provenance.
- No unreviewed or restricted licence enters a training shard.
- No known duplicate or near-duplicate crosses train/validation/test.
- Reports show tokens, documents, bytes, language/domain distribution, quality rejects, OCR failures and licence mix.
- SFT answers and mathematical / engineering solutions have a review or executable verification record.

A target such as 100,000 books is a catalogue/acquisition goal, not a training-readiness criterion. Count usable tokens, domain coverage, document quality and rights status, not only titles.

### WP3 — Prove native training at 1B scale

**Tasks**

1. Use the existing `prepare_1b.py` format and the approved corpus.
2. Run the tiny CPU path to test preparation, validation, checkpoint save/resume and determinism.
3. Rent or access a CUDA GPU for a short 1B pilot. Measure peak allocated/reserved VRAM, tokens/second, validation loss, data-loader time and checkpoint size.
4. Verify that validation loss trends sensibly on a held-out dataset and that a resumed run matches the expected training trajectory within documented numerical tolerance.
5. Run the domain benchmark before and after the pilot; do not infer capability from decreasing next-token loss alone.
6. Export a model-only checkpoint and test local inference.

**Gate**

- Full 1B preset completes a real CUDA smoke run.
- The saved checkpoint resumes from the exact dataset/configuration.
- Model, tokenizer, data manifest and training configuration are versioned together.
- A measured baseline report is produced.
- No production quality claim is made until domain evaluations support it.

### WP4 — Distributed training proof of concept

Build this on a small model first, then validate on 1B. Do not begin with the 1T preset.

**Implementation sequence**

1. Multi-process launch and device mesh setup.
2. FSDP2 sharding of model and optimizer states.
3. Tensor-parallel column/row sharding for attention and SwiGLU projections.
4. Pipeline partitioning with micro-batches.
5. Sharded initialisation that never materialises the full 1T weights on one device or host.
6. Distributed Checkpoint save/load, including topology changes.
7. Deterministic data sampler and data-position resume.
8. Gradient accumulation, activation checkpointing, BF16 and gradient clipping.
9. Failure injection: kill one rank, restart the job and prove it resumes from a consistent checkpoint.
10. Profile memory, communication, step time, tokens/second and GPU utilisation.

**Correctness tests**

- Distributed forward outputs match the unsharded reference within a declared tolerance.
- Gradients match within a declared tolerance.
- Tied embedding weights remain logically identical across pipeline placement.
- Optimizer updates match the reference for the same batch and seed.
- Sharded checkpoints restore model, optimizer, scheduler, RNG and data position.
- Changing world size can reshard a checkpoint without silently losing or duplicating data.

**Gate**

- A repeatable multi-GPU training job runs on the actual target hardware.
- Numerical equivalence, checkpoint recovery and data-order tests pass.
- Throughput and memory are measured on the real interconnect.
- The runbook includes exact software versions and hardware topology.

### WP5 — 1T training runtime

Only begin after WP4 passes.

1. Adapt the 1T module to the validated distributed runtime.
2. Implement meta-device construction and rank-local/sharded parameter initialisation.
3. Ensure input/output embedding tie semantics remain correct across pipeline stages.
4. Implement the production data loader, sequence packing and global batch accounting.
5. Add distributed checkpoint rotation, asynchronous save, resume and disaster recovery.
6. Add monitoring for loss, gradient norm, parameter norm, learning rate, tokens consumed, throughput, GPU memory, network saturation and rank failures.
7. Run progressively larger tests: one layer, a few layers, a few billion parameters, then the complete shape using the intended cluster.
8. Run a tiny overfit test and a short controlled convergence pilot before committing to a long pretraining run.

**Gate**

- No full checkpoint is gathered on one host.
- Peak memory is measured with safety margin on the actual cluster.
- The full 1T shape completes forward/backward and one optimiser step in distributed mode.
- Checkpoint save, restore and failure recovery are demonstrated.
- Validation metrics and loss curves are reproducible.
- Hardware access, storage throughput, interconnect and operating budget are confirmed.

### WP6 — Post-training and research capability

After a base model trains successfully:

1. Build verified SFT tasks for derivations, scientific explanations, research synthesis, coding, tool selection and experiment planning.
2. Add preference data with human-reviewed quality dimensions.
3. Add tool-use traces for Python, statistical tools, engineering solvers, code tests, literature search and controlled simulations.
4. Use executable reward signals where available: tests, numerical tolerances, dimensional analysis, solver convergence and source verification.
5. Add expert review for open-ended experimental design and research synthesis.
6. Evaluate safety and reliability on engineering and scientific tasks; never use benchmark improvement alone as approval for safety-critical use.

### WP7 — Inference and Medha product integration

1. Build a model-serving profile for sharded weights; keep application APIs independent of the training implementation.
2. Estimate and measure weight residency, KV cache, batch size, context length, latency, throughput and concurrency.
3. For the 1T design, plan multi-GPU inference; do not expect a normal workstation or one consumer GPU to host BF16 weights.
4. Integrate the model behind a versioned OpenAI-compatible or equivalent internal model gateway.
5. Keep retrieval, citation verification, project memory, tool registry and code/simulation sandboxes as separate services from the language model.
6. Run the same research benchmark through the full application, not only the raw model endpoint.

**Gate**

- Model outputs are traceable to a specific model checkpoint and inference configuration.
- Serving benchmarks run at realistic context lengths and concurrency.
- Tool execution is sandboxed and permissioned.
- Research answers expose sources and distinguish retrieved evidence, model inference, calculations and simulation output.

---

## 5. Immediate next 10 engineering tickets

| Order | Ticket | Completion evidence |
|---:|---|---|
| 1 | Rebase/port 1B + 1T work onto a branch based on current `main` | Compare report and conflict-reviewed integration branch |
| 2 | Fix Node sandbox status -5 in CI | JS hidden/reference tests pass under bounded memory |
| 3 | Run all skipped CI stages | Lint, audit, secret scan, Compose and image checks complete |
| 4 | Freeze and document the 1T model config | Config checksum and parameter-count test |
| 5 | Produce the scientific benchmark v1 | Sealed task bank with expert/reference checks |
| 6 | Audit the deep-tech corpus registry | Rights and domain coverage report |
| 7 | Produce the first stratified approved token dataset | Manifest, token counts and split-leakage report |
| 8 | Run the 1B tiny/real-CUDA training pilots | Logs, validation loss, throughput and checkpoint-resume report |
| 9 | Build a small FSDP2 + TP distributed prototype | Numerical parity tests and distributed checkpoint recovery |
| 10 | Build a short cluster cost/performance estimate | GPU topology, memory, interconnect, storage and tokens/sec measurements |

---

## 6. Decisions that must not be made by parameter count alone

- Do not assume a 1T dense model is better than a smaller model; compare capability per token, per watt and per rupee.
- Do not start long 1T training before the 1B control, data pipeline, benchmark and distributed runtime have passed.
- Do not treat 100,000 books as sufficient by itself; training requires a measured token budget and diverse, verified scientific and technical examples.
- Do not increase context length without measuring the resulting training and KV-cache cost.
- Do not use unreviewed synthetic answers as a substitute for verified solutions.
- Do not put datasets or checkpoints in normal Git history.
- Do not serve a safety-critical aircraft, propulsion, semiconductor or industrial design directly from unverified model output.

---

## 7. Solo-developer operating model

The solo developer should own architecture, benchmark design, source/licence review, code integration and release decisions. Use cloud GPU access for measured experiments; seek a university, research lab or compute partner before budgeting a 1T training cluster. The 1T branch's example 1,024-rank topology is a planning illustration, not a claim that this resource is available.

**North-star acceptance criterion:** Medha 1T is not considered built when the parameter counter says one trillion. It is considered built only when its full distributed training runtime can initialise, train, checkpoint, resume, converge on a rights-cleared corpus, pass held-out scientific evaluations and serve through Medha with measured reliability.
