# Phase 4 — Native 1B pretraining preflight

## Goal

Add a fail-closed, read-only preflight before an owner attempts Medha's native 1B CUDA run. The preflight validates the prepared token-stream artifact, checks the exact 1B model configuration without allocating its weights, probes the selected CUDA device, and reports a static lower bound for training-state memory.

It does not start training, acquire a corpus, determine whether the source material is legally usable, or prove that a GPU can complete the run.

## Run it

After completing Phase 3's rights review, extraction and token preparation, run:

    python -m medha_local_llm.preflight_1b \
      --data /path/to/medha-tokenized \
      --device cuda \
      --sequence 512 \
      --micro-batch 1 \
      --accumulate 8 \
      --bf16 \
      --out /path/to/reports/medha-1b-preflight.json

The report is printed to stdout and optionally written to a new JSON file. Existing report files are never overwritten. A machine with no available CUDA device returns a blocked report and a non-zero exit code. CPU remains supported only for the tiny random-initialized smoke preset in pretrain_1b.py.

## What is checked

- The prepared directory is an existing, non-symlink directory.
- manifest.json, tokenizer bytes, train and validation token streams match their recorded SHA-256 values and counts.
- The tokenizer vocabulary exactly matches the native 1B preset.
- The requested sequence fits the model context and both splits are long enough.
- The parameter count is measured using the model on PyTorch's meta device, without allocating the 1B weights.
- CUDA availability, device name, compute capability, free/total memory and BF16 support are recorded.
- Free GPU memory is compared with the static lower bound for FP32 parameters, FP32 gradients and the two FP32 AdamW moment buffers used by the current trainer.

## Memory interpretation

The current trainer stores FP32 model parameters and uses AdamW. Its static state lower bound is therefore 16 bytes per parameter: 4 bytes for parameters, 4 bytes for gradients and 8 bytes for the two optimizer moments. BF16 autocast does not remove this state floor.

This is deliberately not presented as a total VRAM estimate. It excludes activations, CUDA context, kernel workspaces, temporary tensors, fragmentation and checkpoint I/O. A GPU can exceed the static floor and still run out of memory. The status REVIEW_REQUIRED means only that no static blocker was detected; it is not a ready-to-train certification. Start with a short, closely monitored pilot and record actual peak allocation before increasing the run.

## Acceptance gates

- Unit tests cover exact static-floor arithmetic, corpus integrity, CPU/no-CUDA blocking, insufficient-memory blocking, BF16 capability, unsafe corpus paths and report immutability.
- Current-head CI must pass before the phase is considered reviewed.
- The owner must inspect every included title's rights, attribution and extracted scientific quality.
- The owner must run a short CUDA pilot and retain measured peak memory, throughput, loss and checkpoint/recovery evidence before a longer run.

## Explicit non-claims

No PDFs were downloaded, no real corpus was reviewed, no GPU was allocated and no 1B training was run by this phase. A preflight report cannot validate licence status, scientific correctness, convergence or capability. Medha continues to initialize its own weights randomly; this phase adds no external model or external inference dependency.
