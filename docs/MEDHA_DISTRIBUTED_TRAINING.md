# Nivo distributed pretraining

`medha_local_llm.pretrain_distributed` trains the native Medha decoder with PyTorch FSDP2. It constructs the model on the meta device and initializes only the rank-local shards. With `--tensor-parallel` and `--pipeline-parallel`, FSDP gathers only the tensor slice of a block assigned to its stage and shards gradients and optimizer state across the data axis. CUDA can use BF16 for compute with FP32 gradient reduction and AdamW state.

## Verify locally

Use Python 3.11, PyTorch 2.15.0 and NumPy 2.3.5. PyTorch distributed uses NumPy for internal serialization. The local tests use CPU and Gloo. On Windows, the test launcher uses a temporary rendezvous file and disables the shared TCP store because the CPU wheel lacks libuv. Each invocation has a separate file. Linux CI continues to use standalone torchrun. This setting applies only to the local tests. It does not configure cluster networking.

```sh
python -m unittest medha_local_llm.tests.test_pretrain_distributed
```

The restart suite covers two FSDP ranks and eight ranks with two ranks on each of the data, tensor and pipeline axes. It compares model and optimizer tensors bit for bit with uninterrupted runs. A hidden partial checkpoint simulates an interrupted save.

## Tensor and pipeline parallelism

`medha_local_llm.model_parallel` constructs only the decoder blocks owned by a pipeline stage. It shards the query, key, value, gate and up projections by output features and the attention output and feed-forward down projections by input features. Each rank owns whole attention heads. The residual stream stays replicated across the tensor group. GPipe exchanges activations and gradients between pipeline stages. The embedding and head remain replicated across tensor ranks. The endpoint stages initialize their copies identically and sum their gradients before each optimizer update when those weights are tied.

```sh
python -m unittest medha_local_llm.tests.test_model_parallel
```

The four-rank and eight-rank CPU tests compare logits, loss, gradients and two AdamW updates against a dense model. The eight-rank test also checks the global clipping norm across all three axes. The metadata test partitions the exact 1T architecture into 16 stages and checks compatibility with eight tensor ranks. The CLI counts each training token once across tensor and pipeline ranks and stores each pipeline stage under its own checkpoint key. Resume requires the original topology. CUDA parity and production throughput still need validation.

## Packed documents and loss

All ranks must use the same tokenizer and immutable corpus. Both prepared int16 and int32 streams are supported. Each replica draws its own deterministic windows. Tensor ranks and pipeline stages in that replica reconstruct the same integer document IDs. The attention mask is causal within each document. A final target at the start of a new document is excluded even when it falls just beyond the input window.

For one update, let N be the total count of valid targets across all microbatches and data replicas, and D the number of data replicas. Each microbatch backpropagates its summed cross-entropy times D/N. FSDP averages over D. GPipe applies no additional microbatch scaling. Validation divides summed loss by the number of valid targets and counts each model replica once.

The log reports raw input positions in `tokens_seen`, valid training targets for the latest update in `scored_tokens_this_step`, and all valid validation targets in `validation_scored_tokens`. Throughput includes validation and checkpoint work through the reported step. V2 distributed checkpoints record document isolation and token weighting. Older distributed checkpoints used a different objective and cannot resume here. The single-process trainer retains its own backward-compatible resume path.

The packed mask currently takes quadratic space per sequence and stage. Test memory at the intended sequence length before scheduling long runs. CPU results cannot establish CUDA or NCCL readiness.

## Validate a GPU cluster

Use the same CUDA/NCCL-enabled PyTorch build on all nodes. Run one process per GPU. All ranks must see the same corpus manifest and a single shared checkpoint directory at the same absolute path. Point every rank on a node at the same immutable token files. The first local rank verifies the token-file checksums once per node, and every rank verifies the tokenizer, manifest identity and file sizes.

On each node, with the same coordinator address and job ID, launch the same command. Set `GPUS_PER_NODE`, `NODES`, `HEAD_HOST`, `JOB_ID`, `CORPUS`, and `RUN_DIR` from the scheduler. Keep training checkpoints outside Git.

```sh
torchrun --nnodes="$NODES" --nproc-per-node="$GPUS_PER_NODE" \
  --rdzv-backend=c10d --rdzv-endpoint="$HEAD_HOST:29400" --rdzv-id="$JOB_ID" \
  --module medha_local_llm.pretrain_distributed --device cuda --bf16 \
  --preset research-1b --data "$CORPUS" --checkpoint "$RUN_DIR" \
  --steps 2 --sequence 512 --micro-batch 1 --accumulate 1 \
  --warmup 1 --schedule-steps 20 --save-every 1 --eval-batches 1
```

Prepare the input using `medha_local_llm.prepare_1b`. The 1B and 1T presets require a 32,768-token vocabulary. Give each new run its own output directory. For a resume, add `--resume "$RUN_DIR/step-000000000002"` and raise `--steps` within the original schedule. Keep the world size and training settings fixed. Checkpoints save shards and run metadata in a temporary sibling directory and publish the completed step with a same-filesystem rename. Hidden partial directories can accumulate after interruption. Resume from a published step directory on storage you trust.

Before attempting `--preset research-1t`, validate the 1B job with `--tensor-parallel 2 --pipeline-parallel 2`, resume it on the target hardware, and measure peak memory and throughput under the intended interconnect. For the 1T layout, pass `--tensor-parallel 8 --pipeline-parallel 16`. The world size must be a multiple of 128. Dividing it by 128 gives the number of data replicas, and tensor groups occupy consecutive ranks.

The 1T path checks a necessary free-memory floor for FP32 AdamW shards on the heaviest stage. It includes the replicated normalization and endpoint tensors. It excludes activations, the gathered layer working set and communication buffers. Reserve storage for multiple checkpoint generations. Use a separate 1T run directory and establish a forward, backward, optimizer step and checkpoint restart with short sequences before scaling context and duration. No multi-GPU or 1T performance measurements have been established for this implementation.

Run the same memory-floor calculation before allocating a cluster. For 256 ranks with 80 GiB of available memory per GPU, use:

```sh
python -m medha_local_llm.research_1t --tp 8 --pp 16 --shard 2 --gpu-gib 80
```

Read `trainer_fp32_adamw_state_floor_per_gpu_gib` for the current trainer. A passing floor leaves peak memory to be measured on the cluster.

## Cluster capacity and procurement gate

Do not request or reserve a full training cluster from a parameter-count estimate alone. The memory calculation above is a lower bound for model and optimizer state; it does not include activations, gathered layers, attention workspace, communication buffers, filesystem cache, or spare capacity.

Before committing to a provider or reservation:

1. **Qualify the 1B model first.** Run a short CUDA forward/backward/optimizer step, save a distributed checkpoint, stop the job, and resume it on the same topology.
2. **Measure, do not extrapolate blindly.** Record the maximum per-rank allocated and reserved memory, sustained tokens per second, validation loss, checkpoint write/read time, and recovery behavior. Repeat at the intended sequence length and microbatch.
3. **Verify the fabric.** Confirm NCCL collectives, topology placement, all-to-all or point-to-point traffic used by tensor/pipeline groups, and bandwidth under contention. Keep tensor-parallel groups within a node where possible.
4. **Verify shared storage.** Test cross-node visibility of temporary checkpoint directories and atomic publication markers. Use storage with documented consistency guarantees; do not assume a successful local rename is sufficient across nodes.
5. **Get a written quote.** Ask providers to quote the exact GPU SKU/count, minimum reservation duration, networking fabric, shared storage throughput/capacity, egress, taxes, capacity guarantee, cancellation terms, and support. Published on-demand rates are not a reservation or availability guarantee.
6. **Use separate run directories.** Keep corpora and checkpoints outside Git, restrict access, and reserve enough capacity for at least two complete checkpoint generations plus temporary writes.

The first 1T qualification should be a short, supervised run with a small context and a two-step checkpoint/restart. It must establish a finite loss, successful optimizer update, peak memory, throughput, and recovery before scaling context or duration. A capacity-floor check passing is not evidence that the cluster can train the model.
