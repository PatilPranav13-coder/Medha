# Nivaru's from-scratch research model

The [unified native model](../docs/UNIFIED_NATIVE_MODEL.md) combines three native decoder checkpoints and a learned router into one artifact served through the main workspace. Its research design supports 100M-, 1B- and 1T-class decoders.

This folder contains an experimental decoder-only Transformer trained from random initialization. Its byte-level BPE tokenizer, RoPE, RMSNorm, SwiGLU, grouped-query attention, KV cache, and versioned checkpoint format are learning and research code. The small model is not Nivaru's production assistant brain and is not retrained as part of the public-beta work.

The [instruction-following pilot](../docs/NIVO_INSTRUCTIONS.md) continues the decimal model from the numbers experiment. Its evaluation includes eight languages, Python paraphrases and conversations replayed with the model's own replies.

The [list, equation and dialogue experiment](../docs/NIVO_TRANSFER_RESULTS.md) continues the refined weights. It includes frozen list tasks, reversed engineering measurements, localized tutoring and three-turn name changes.

The [100-layer Nivaru checkpoint](../docs/NIVO_100_LAYERS.md) expands the three-block dialogue pilot to 100 independently trained Transformer blocks. The original experiment and artifact identifiers retain the previous Nivo name. See the controlled depth comparison, multilingual recall results and CPU costs before choosing a checkpoint.

The [multilingual Nivaru continuation](../docs/NIVARU_LOCAL_RECALL.md) trains the final two blocks and two copy mechanisms, tests rephrased and local-script instructions and measures CPU latency across eight languages.

## Tokenization

The [native tokenizer guide](../docs/NIVO_TOKENIZER.md) covers version selection, checkpoint compatibility, protected roles, and the CPU benchmark.

## Development

Use Python 3.11+ and install `requirements.txt` from the repository root. To run this folder's tests exactly as CI does:

```powershell
cd medha_local_llm
python -m unittest discover -s tests
```

For the licensed data pipeline, validation, pretrained pilot and conversation continuation see [Nivaru training and evaluation](../docs/NIVO_NUMBERS.md).

The bundled nine conversations support a short installation check. Run the following command only for that purpose.

```powershell
cd ..
python -m medha_local_llm.train --tokenizer-version 3 --steps 25
```

The supervised chat trainer accepts complete User/Nivaru pairs, historical Nivo and Medha replies and explicitly authored chat JSONL with `--format jsonl`. Never feed it unreviewed user conversations. It refuses to replace a checkpoint unless `--overwrite` is set. New training uses tokenizer v3. The [coding and equations experiment](../docs/NIVO_TRANSFER.md) describes how to continue the [v3 pilot](../docs/NIVO_TOKENIZER_V3.md) without replacing it. The [v2 experiment](../docs/NIVO_CHAT_PILOT.md) documents the older checkpoint.

The development server loads a checkpoint from `checkpoints/medha.pt` (or `MEDHA_EXPERIMENTAL_CHECKPOINT`) and serves the small demo UI:

```powershell
cd ..
python -m medha_local_llm.app
```

The launch backend uses `medha_local_llm` as a library, but production chat should use the operator-selected local open-weights instruct model through the configured brain adapter.

Only train on text you own, text with a compatible licence, or material you have permission to use. Never commit `.pt` weights.

## Native one-billion-parameter track

The [Nivaru 1B research runbook](../docs/MEDHA_1B_RESEARCH.md) prepares approved
starter-pack records, builds a native tokenizer, and trains the existing
architecture from random initialization with resumable checkpoints. It is
separate from the toy chat trainer above and does not supply trained weights.

## Native one-trillion-parameter design

The separate [Nivaru 1T design](../docs/MEDHA_1T_RESEARCH.md) verifies about one
trillion unique dense parameters without allocating weights and estimates a
sharded state floor. No 1T checkpoint or distributed training runtime is
included.

### Coding pilot

The native CPU coding pilot trains on original fixtures and records functional baseline and post-training scores. See [reproduction, catalogue provenance and acceptance limits](../docs/MEDHA_CODING_PILOT.md).

The [100-layer recovery experiment](../docs/NIVARU_RECOVERY.md) continues the local recall checkpoint with an update for list programs and separate English preference, comparison and arithmetic components. It includes offline reproduction and evaluation commands.

The [deduction and conversation continuation](../docs/NIVARU_INFERENCE.md) adds an optional fifth readout for simple English premises and short informal exchanges. The report includes training commands, complete dialogue scores and examples of reasoning that remains out of reach.

The [English readout](../docs/NIVARU_ENGLISH.md) adds a direction classifier and a recurrent short-reply model. The [Transformer training report](../docs/NIVARU_CORE.md) covers the separate two-block fine-tunes, including raw language-model tests, regression losses, checksums and reproduction commands.

The [six-block continuation](../docs/NIVARU_RETENTION.md) compares rehearsal with a frozen reference path and a learned per-reply choice. It measures the bare Transformer separately from the integrated model.

The [Nivo Phase 1 experiment](../docs/NIVARU_PHASE1.md) trains eight independent copies of decoder blocks for evidence and integer arithmetic. It includes a paired retention check and the separate 98,997,900-parameter pretraining preset. Both are opt-in research paths.

The [Nivo local studio guide](../docs/NIVO_STUDIO.md) covers the optional trained coding and conversation modules, landscape illustrations, browser downloads and reproducible checks. Use both checkpoint paths to enable the new skills.
