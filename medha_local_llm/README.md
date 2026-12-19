# Medha's from-scratch research model

See [native training and compatibility](../docs/NATIVE_TRAINING.md) for 32-bit token streams, tokenizer v2, document isolation, assistant-only supervision and CPU measurements.

The [unified native model](../docs/UNIFIED_NATIVE_MODEL.md) combines three native decoder checkpoints and a learned router into one artifact served through the main workspace. Its research design supports 100M-, 1B- and 1T-class decoders.

This folder contains an experimental decoder-only Transformer trained from random initialization. Its byte-level BPE tokenizer, RoPE, RMSNorm, SwiGLU, grouped-query attention, KV cache, and versioned checkpoint format are learning and research code. The native CPU experiments use temporary research models and leave the deployed assistant unchanged.

## Development

Use Python 3.11+ and install requirements.txt from the repository root. To run this folder's tests exactly as CI does:

    cd medha_local_llm
    python -m unittest discover -s tests

Train only when intentionally working on the research track:

    cd ..
    python -m medha_local_llm.train --steps 2500

The development server loads a checkpoint from checkpoints/medha.pt (or MEDHA_EXPERIMENTAL_CHECKPOINT) and serves the small demo UI:

    cd ..
    python -m medha_local_llm.app

The launch backend uses medha_local_llm as a library, but production chat should use the operator-selected local open-weights instruct model through the configured brain adapter.

Only train on text you own, text with a compatible licence, or material you have permission to use. Never commit .pt weights.

## Native one-billion-parameter track

The [Medha 1B research runbook](../docs/MEDHA_1B_RESEARCH.md) prepares approved starter-pack records, builds a native tokenizer, and trains the existing architecture from random initialization with resumable checkpoints. It is separate from the toy chat trainer above and does not supply trained weights.

Before attempting a 1B run, use the [Phase 4 pretraining preflight](../docs/PHASE4_PRETRAINING_PREFLIGHT.md) to verify the token artifact and inspect the target CUDA device's static memory floor. Use [Phase 5 run telemetry](../docs/PHASE5_PRETRAINING_TELEMETRY.md) to record pilot loss, throughput, CUDA memory and checkpoint measurements. A passing preflight still requires a short monitored pilot.

## Native one-trillion-parameter design

The separate [Medha 1T design](../docs/MEDHA_1T_RESEARCH.md) verifies about one trillion unique dense parameters without allocating weights and estimates a sharded state floor. No 1T checkpoint or distributed training runtime is included.

### Coding pilot

The native CPU coding pilot trains on original fixtures and records functional baseline and post-training scores. See [reproduction, catalogue provenance and acceptance limits](../docs/MEDHA_CODING_PILOT.md).
