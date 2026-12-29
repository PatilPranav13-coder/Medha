# Phase 5 — Native pretraining run telemetry

## Goal

Make a real native pretraining pilot measurable and reproducible. The trainer can now emit a JSON Lines telemetry stream alongside its resumable checkpoint. The stream records the run identity, model and data fingerprints, training settings, device details, periodic loss/throughput/memory measurements, checkpoint costs, resume boundaries and completion/failure status.

This is instrumentation around the existing randomly initialized Medha trainer. It does not alter the model architecture, create training examples, or imply that any 1B run has occurred.

## Run with telemetry

After Phase 3 corpus review and Phase 4 preflight, pass a new metrics path to the existing trainer:

    python -m medha_local_llm.pretrain_1b \
      --data /path/to/medha-tokenized \
      --checkpoint /path/to/medha-1b-train.pt \
      --preset research-1b \
      --device cuda \
      --bf16 \
      --sequence 512 \
      --micro-batch 1 \
      --accumulate 8 \
      --steps 20 \
      --warmup 10 \
      --schedule-steps 100000 \
      --save-every 10 \
      --metrics-out /path/to/reports/medha-1b-pilot.jsonl

The JSONL file is created exclusively; existing metrics files are never overwritten. Use a different metrics file for each invocation, including each resumed segment. Keep checkpoints, token streams and reports outside Git.

## Events and measurements

- run_started: UTC timestamp, trainer/PyTorch/CUDA versions, exact model config and parameter count, tokenizer and dataset fingerprints, train/validation split hashes and token counts, training settings, starting/target step and CUDA device properties.
- checkpoint_metrics: optimizer step, absolute and invocation token counts, mean training loss across that optimizer step's micro-batches, validation loss, learning rate, synchronized step wall time, step and invocation throughput, batch-preparation enqueue time, validation time, checkpoint write time/size and CUDA current/peak allocated/reserved memory (when CUDA is used).
- run_completed: final step and durable checkpoint step, steps/tokens completed in this invocation, average training-step throughput, checkpoint/export sizes and elapsed time including validation and saves.
- run_failed: last completed optimizer step, last durably saved checkpoint step and exception type. The exception is re-raised; telemetry does not hide failures.

Metrics are emitted at the existing save-every checkpoints and at the end of a run. They are not a per-token trace. batch_prepare_seconds measures host-side batch construction and copy enqueue time; synchronized step_seconds captures completion of the optimizer update. The invocation average excludes validation and checkpoint I/O, while the completion elapsed time includes them.

## Interpreting GPU numbers

Peak allocated/reserved memory is reported from PyTorch's CUDA allocator for the interval since the previous telemetry event. It is not total board memory consumption and does not include every driver or external-process allocation. Compare it with device-level monitoring when sizing a real job. Tokens/second is computed from configured input tokens per optimizer step divided by synchronized step wall time; it is a training throughput measure, not generation speed.

## Resume behaviour

Each invocation writes a separate JSONL file. A resumed run records its starting step and absolute checkpoint step, while run_tokens_seen and average throughput describe only the current invocation. This avoids inventing wall-clock measurements for the previous process. The checkpoint already retains model, optimizer, sampling RNG, PyTorch RNG, CUDA RNG and data/config identity; this phase does not change checkpoint compatibility.

## Acceptance gates

- Tiny CPU tests verify run-start, checkpoint and completion events, throughput/loss/checkpoint fields, resume segmentation and no-overwrite behaviour.
- Current-head CI must pass.
- The owner must run the native 1B pilot on approved data and actual CUDA hardware, preserving JSONL telemetry and the checkpoint.
- Record target GPU, software versions, peak memory, throughput, validation trend and checkpoint/recovery behaviour before planning a longer job.

## Explicit non-claims

No GPU was allocated and no 1B run was started by this phase. CPU fixture tests validate telemetry plumbing only. JSONL metrics do not validate scientific corpus quality, legal rights, convergence, model capability or production readiness.
