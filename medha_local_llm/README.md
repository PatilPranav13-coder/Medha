# Medha's from-scratch research model

See [training Medha on an open language model](../docs/LANGUAGE_TRANSFER.md) for the separate CPU adapter experiment and signed-in chat integration.

The [unified native model](../docs/UNIFIED_NATIVE_MODEL.md) combines three native decoder checkpoints and a learned router into one artifact served through the main workspace. Its research design supports 100M-, 1B- and 1T-class decoders.

This folder contains an experimental decoder-only Transformer trained from random initialization. Its byte-level BPE tokenizer, RoPE, RMSNorm, SwiGLU, grouped-query attention, KV cache, and versioned checkpoint format are learning and research code. The small model is not Medha's production assistant brain and is not retrained as part of the public-beta work.

See [native skill measurements and training commands](../docs/NATIVE_SKILLS.md) for the CPU coding, conversation, source selection and flowchart experiments.

## Development

Use Python 3.11+ and install `requirements.txt` from the repository root. To run this folder's tests exactly as CI does:

```powershell
cd medha_local_llm
python -m unittest discover -s tests
```

Train only when intentionally working on the research track:

```powershell
cd ..
python -m medha_local_llm.train --steps 2500
```

The development server loads a checkpoint from `checkpoints/medha.pt` (or `MEDHA_EXPERIMENTAL_CHECKPOINT`) and serves the small demo UI:

```powershell
cd ..
python -m medha_local_llm.app
```

The launch backend uses `medha_local_llm` as a library, but production chat should use the operator-selected local open-weights instruct model through the configured brain adapter.

Only train on text you own, text with a compatible licence, or material you have permission to use. Never commit `.pt` weights.

## Native one-billion-parameter track

The [Medha 1B research runbook](../docs/MEDHA_1B_RESEARCH.md) prepares approved
starter-pack records, builds a native tokenizer, and trains the existing
architecture from random initialization with resumable checkpoints. It is
separate from the toy chat trainer above and does not supply trained weights.

## Native one-trillion-parameter design

The separate [Medha 1T design](../docs/MEDHA_1T_RESEARCH.md) verifies about one
trillion unique dense parameters without allocating weights and estimates a
sharded state floor. No 1T checkpoint or distributed training runtime is
included.

### Coding pilot

The native CPU coding pilot trains on original fixtures and records functional baseline and post-training scores. See [reproduction, catalogue provenance and acceptance limits](../docs/MEDHA_CODING_PILOT.md).
