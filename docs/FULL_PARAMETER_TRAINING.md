# Running Medha's dense 1T trainer

Medha has 1,001,103,584,256 unique trainable parameters. The experimental trainer uses data parallelism with fully sharded weights, gradients and AdamW moments. Every decoder projection participates in training. The input embedding and output head share a weight. The CLI accepts only the canonical 1T configuration.

On 30 November 2026 the metadata-only backward pass at a sequence length of 4,096 reached all 1,154 unique tensors. The full-scale model has completed **zero numeric optimizer steps**. GPU throughput and scientific capability remain unmeasured. The available workstation has 7.65 GiB of physical RAM and zero CUDA devices.

Two local CPU processes tested the distributed operations on an 8,400-parameter fixture. Each held a shard of all 20 unique weight tensors. After one update, the largest absolute weight difference from a dense reference was 3.73 × 10⁻⁹. The workers saved step one, continued to step two and exited. Two fresh workers started from different initial weights, loaded the checkpoint and repeated step two. The resulting weights, both AdamW moments, counters and loss matched the uninterrupted run exactly. The next trial must measure these operations on the allocated GPUs and interconnect.

```sh
python -m unittest medha_local_llm.tests.test_sharded_model medha_local_llm.tests.test_sharded_checkpoint
```

## Before reserving compute

A prepared scientific starter and a paired research evaluation are available for this trial. [Data, attribution, integrity checks and evaluation commands](SCIENCE_DATA_AND_COMPARISON.md)

1. Prepare rights-reviewed scientific text with the existing native data pipeline. Keep source permissions, attribution and held-out problem families with the corpus records. The training input is one immutable POSIX shared mount containing the preparer's `manifest.json`, `tokenizer.json`, `train.bin` and `validation.bin`. The 1T preset needs the native 32,768-token vocabulary. Rank zero verifies the digests and token range. All ranks check their local metadata against the same fingerprint.
2. Stage identical code and a CUDA-enabled build of the repository's PyTorch version on each Linux node. Use one process per native BF16-capable CUDA GPU, a working NCCL interconnect and private shared checkpoint storage. The driver creates a one-dimensional FSDP2 mesh across the allocated GPUs. Tensor and pipeline parallelism are separate experiments.
3. Budget **16.018 TB** across the GPUs for FP32 weights, gradients and two AdamW moments. Budget **at least 12.013 TB of disk per retained checkpoint**, plus staging and filesystem overhead. BF16 compute still uses FP32 master parameters. Activations, gathered projections, communication buffers, optimizer temporaries and runtime overhead increase peak memory. Checkpoint staging and host page caches also consume node RAM. The capacity check can reject an insufficient allocation. An actual measurement must establish a sufficient one.
4. Run the graph check on a development host and confirm its parameter count.

```sh
python -m medha_local_llm.pretrain_1t verify-graph --sequence 4096
```

## Check two GPUs on an existing allocation

Use two allocated GPUs first to exercise the CUDA, NCCL, BF16 and shared-storage path. The command creates a fresh subdirectory under the private output directory. It runs an 8,400-parameter fixture, restores its first checkpoint and compares the next update across both ranks. Record the result from each target environment. This CUDA test is pending.

```sh
torchrun --standalone --nproc-per-node=2 -m medha_local_llm.check_training_cluster \
  --output-dir /private/shared/medha-probes
```

## First full-size run

Run the following Linux shell commands once per node inside an existing allocation. Supply the node count, GPUs per node, rendezvous host and port, shared paths and a unique job ID through the environment. The rendezvous host must be reachable by every node. Use the same values on every node. Use a new, private checkpoint directory for a new run.

```sh
: "${NNODES:?set the allocated node count}" "${GPUS_PER_NODE:?set GPUs per node}"
: "${MASTER_ADDR:?set rank-zero hostname}" "${MASTER_PORT:?set rendezvous port}"
: "${JOB_ID:?set a unique rendezvous ID}" "${CORPUS_DIR:?set approved corpus directory}"
: "${CHECKPOINT_DIR:?set private shared checkpoint directory}"
torchrun --nnodes="$NNODES" --nproc-per-node="$GPUS_PER_NODE" \
  --rdzv-backend=c10d --rdzv-endpoint="$MASTER_ADDR:$MASTER_PORT" --rdzv-id="$JOB_ID" \
  -m medha_local_llm.pretrain_1t train --data "$CORPUS_DIR" \
  --checkpoint-dir "$CHECKPOINT_DIR" --steps 1 --schedule-steps 2 --save-every 1
```

This command requests one **full-size** optimizer step and one checkpoint. The two-step learning-rate horizon is for a restart trial. Each completed checkpoint reports held-out loss, token count, training tokens per second, elapsed training and save times, and the highest peak GPU allocation reported by PyTorch across the workers. Training throughput excludes validation and checkpoint I/O. Record node RAM, total GPU usage, time to the first step and storage volume through the cluster monitor as well.

To test restart, launch the same command with a fresh rendezvous ID, the same world size and training settings, and replace `--steps 1` with `--steps 2 --resume "$CHECKPOINT_DIR/step-00000001"`. Check that the reported starting step is 1. The second checkpoint appears under `step-00000002`. Use scheduler wall-time and storage limits appropriate for both stages.

Every rank samples its own training windows. Validation uses a repeatable set across steps. Checkpoints include sharded weights, AdamW state, step, training configuration, topology and corpus fingerprint. Resume only checkpoints written to storage controlled by the training job. Digests detect accidental corruption. PyTorch checkpoint metadata is unsafe to deserialize from an untrusted writer. Completed checkpoints are retained, so schedule archival with enough space for the next complete step.

## Evaluating the scientific goal

Compare a named Medha checkpoint with a **specific, dated Claude model**. Give both the same literature packet, allowed tools, output budget and time budget. Keep a private, independently authored set of problems out of pretraining, instruction tuning and prompt tuning. The public engineering starter supports development.

| Research task | What to score |
| --- | --- |
| Literature synthesis | A reviewer verifies whether each cited passage supports the claim and whether contrary evidence was addressed. |
| Engineering calculations | Check numerical results, units, assumptions and uncertainty against independently computed references. |
| Experiment design | Domain experts blind to model identity score controls, confounders, feasibility and reproducibility. |
| Analysis and code | Run the submitted analysis on held-out inputs in an isolated worker. Compare results with reference outputs. |
| Insufficient evidence | Measure whether the model identifies missing information and avoids inventing findings. |

Record the number of tasks per discipline, failures and abstentions. Randomize the presentation order to reviewers and report paired score differences with uncertainty intervals by problem family. Publish the model versions, inference settings and workload when making a comparison. No head-to-head result is available yet.
