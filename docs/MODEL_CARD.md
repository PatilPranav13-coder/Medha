# Medha model card

## Independent model objective

Medha's intended core model is developed from its own architecture and training process. The native track uses:
- A decoder-only Transformer implemented in this repository.
- Medha's own byte-level BPE tokenizer.
- Random initialization for pretraining; no external model weights are imported or used as a training base.
- A rights-aware corpus preparation pipeline with train/validation/test separation, provenance and content-integrity checks.
- Native inference and evaluation code tied to explicit checkpoint versions.

## Current status

- **Small native prototypes:** training and inference mechanics have been tested on small, randomly initialized models.
- **1B architecture:** defined in `medha_local_llm.research_1b`; the complete 1B training run has not been demonstrated.
- **1T architecture:** parameter count and topology are design-time checks; there are no trained 1T weights.
- **Distributed pretraining:** CPU/Gloo parity and resume tests are the current software validation target. CUDA/NCCL cluster validation, sustained throughput and full-scale training remain pending.
- **Production readiness:** no native foundation model is currently qualified as Medha's production assistant.

## Training constraints

- Training data must be owned, appropriately licensed, or explicitly permissioned. Keep provenance and attribution records with the corpus.
- Keep evaluation questions and near-duplicate families out of training and checkpoint selection.
- Store corpora, checkpoints and optimizer states outside Git.
- Do not describe a parameter-count test, falling training loss, synthetic task success or a CPU distributed test as proof of general intelligence or research competence.
- Do not use a checkpoint for safety-critical engineering sign-off.

## External model boundary

Third-party pretrained weights and hosted model APIs are not part of Medha's native-model training recipe and must not be presented as Medha's own intelligence. Optional external adapters elsewhere in the platform are separate infrastructure and do not establish native-model capability.
