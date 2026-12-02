# Medha Data Pool v1 pilot · 2 December 2026

The approved-source run examined 104 English records. Four catalogue-approved pretraining documents were eligible. Native preparation emitted 709 training tokens and 642 validation tokens. Accepted engineering instruction examples stand at **0 of 10,000**.

| Product | Inputs | Train / validation / test | Accepted for training | Rejected | Quarantined | Sealed eligible | Training export |
|---|---:|---|---:|---:|---:|---:|---:|
| Pretraining | 4 | 2 / 2 / 0 | 4 | 0 | 0 | 0 | 4 |
| SFT | 82 | 82 / 0 / 0 | 0 | 73 | 9 | 0 | 0 |
| Preference | 9 | 9 / 0 / 0 | 0 | 8 | 1 | 0 | 0 |
| Evaluation | 9 | 0 / 0 / 9 | 0 | 8 | 0 | 1 | 0 |
| Total | 104 | 93 / 2 / 9 | 4 | 89 | 10 | 1 | 4 |

The offline release contains the same 100 originals, with the same family and admission counts and no publisher documents. It is a separate reproducibility run. Its rows must not be added to the 104. Production fixture contributions are zero. The 100 generated records represent 11 independent task families. The synthetic portion is 100/100 of originals, 100/104 (96.15%) of all inputs and 0/4 of training exports. Every SFT, preference and evaluation candidate is synthetic. Both pretraining sources are nonsynthetic. Per-decision, product and domain numerators and denominators are in the release manifest.

| Source or domain | Input records | Outcome |
|---|---:|---|
| LTX-014 · fluid mechanics | 2 | Two CC BY 4.0 paragraphs in training |
| LTX-009 · optics | 2 | Two CC BY 4.0 paragraphs in validation |
| Medha original · algorithms | 10 | Inclusive interval union |
| Medha original · software | 18 | Nine Python and nine JavaScript debugging candidates |
| Medha original · agent | 18 | Permission and read-only recovery simulations |
| Medha original · assistant | 9 | Structured JSON ordering |
| Medha original · circuits | 9 | Ideal unloaded divider |
| Medha original · statistics | 9 | Exact mean of paired readings |
| Medha original · research | 9 | Grounded count from a named synthetic trial |
| Medha original · scientific computing | 9 | Preferences for invalid intervals |
| Medha original · mechanics | 9 | Held-out unit-bearing energy tasks |

### Source evidence and native outputs

The selected engineering chapters are from Habib Ahmari and Shah Md Imran Kabir's *Applied Fluid Mechanics Lab Manual*. The optics selections credit OpenStax via Elizabeth McCormack, Bowdoin College and LibreTexts. Each row includes the original URL, paragraph digest, page-credit link, acquisition time, version and change notice. The pilot fetched 631,794 HTML bytes in total and kept four reviewed passages. It used no earlier bulk corpus, scraped code or private conversations.

Native preparation counted exactly **1,351** BOS/EOS-inclusive tokens in four documents. Training and validation are different books. The validation text and sealed questions contributed zero tokenizer-training bytes. Counts for pending candidates were not measured in tokens. The SFT and preference JSONL preserve their typed fields for review. No compatible structured SFT or preference optimizer has been validated. The user-facing runbook documents the loader contracts.

### Verification and exclusions

Of 104 inputs, 86 passed their applicable deterministic checks, including the four publisher passages. All 18 code variants have execution status `not_run`. The 16 duplicate code variants were filtered before replay. The two surviving debug candidates received bound unavailable receipts. The host reported Docker cgroup driver `none` and no CPU-quota, memory, swap or PID limit support. The existing memory integration test allowed an allocation over its requested limit. The new factory fails closed on that host. A preliminary Python calculation in that environment contributes zero compliant worker cases. Verified languages and frameworks are both zero. No code lint or type-check coverage is claimed for individual candidates.

The 89 rejections comprise one exact duplicate, 80 near duplicates and eight overlaps with the sealed pilot family. No collision with the two registered repository collections was found. The filter compared NFKC/casefolded tokens and numeric-normalized five-token shingles using Jaccard similarity at or above 0.82. It checked 437 reference fields or structured blocks across 210 capability tasks and 12 research cases. The collection digests are recorded in the manifest. Short/common fragments cannot establish independent leakage. External benchmark datasets and semantic paraphrases beyond the filter's reach remain outside this result.

Ten unique training-side families remain in quarantine. Eight require human, safety and factuality review. Two also require a compliant executable verification. A simulated instrument observation is preserved as simulation evidence. No model reviews, independent human reviews, paid calls, paper reproductions, physical validations or engineering approvals occurred.

### Release files and costs

The data root on the task's cloud machine is `/workspace/medha-data-pool-v1`. The `approved-current` and `offline-current` aliases identify the releases below. Each immutable directory contains its dataset card, hash receipt, decision ledger, provenance, typed data and verification evidence.

| Run | Release directory | SHA-256 of release.json | Total file bytes | Elapsed |
|---|---|---|---:|---:|
| Approved | `4fe1b0784b0710e5d0c6ccc94a34eb5a7ad46bd647e7a0a5fd9b8a35846ffcba` | `6bf862980aa95e11d5517e04d4ea8cc652e5f0680cd0fee48e9be17a3f002f13` | 411,397 | 4.854 s |
| Offline | `acfb812d60b317beae03c30079221ed3ce08f40769eadca3c8a10557831ed835` | `8097f99f753f71bb3f22e6e00f3f5409464267225cab7fcf3d671d2c41e8c93b` | 376,341 | 0.478 s |

The approved resume took 0.184 s and returned the same manifest. The plan took 0.242 s. Storage uses logical bytes for all release files including their receipts; it excludes tooling and checkpoints. External generation cost was USD 0. Cloud host billing was not measured.

### Validation gates

The initial offline workspace run had 246 passes and six explicit capability Docker skips. The standalone 18 factory tests are already included in backend discovery. Package snapshots underwent the full offline suites before commit. The pilot adds deterministic tests for source rights, immutable pins, tampered review receipts, scoped exports, tokenizer isolation, sealed matching, resource controls and atomic restart, plus one opt-in worker integration. See `docs/DATA_POOL_RUNBOOK.md` for the concrete integration command and `docs/VALIDATION.md` for repository suites.

**PENDING OWNER RUN** for actual Python and JavaScript factory replay on an enforcing Docker host. The exact command is in the runbook under verification workers. For the existing full capability suite on the same host, provision CI's tagged Python and Node images and run `MEDHA_SKIP_DOCKER_TESTS=0 python -m unittest discover -s evals/capability -v`. Both selected books passed live acquisition; other sources retain their catalogue statuses. Expanding sources requires underlying rights and attribution review, and generating accepted engineering examples requires the existing quality and review gates. No provider or credentials are needed for this local pilot.

The final local offline suite recorded 264 passes and seven explicit skips across distinct tests. The separate three-test Python worker probe recorded two passes and one failed memory-limit check. Frontend production build and lint, Python correctness lint, Compose configuration, tracked-secret scan and both dependency advisory audits passed. Production image builds, live PostgreSQL migration and HTTP deployment validation were outside the measured pilot gates.
