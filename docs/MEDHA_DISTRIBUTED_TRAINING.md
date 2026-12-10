# Medha distributed pretraining

`medha_local_llm.pretrain_distributed` trains the native Medha decoder with PyTorch FSDP2. It constructs the model on the meta device and initializes only the rank-local shards. With `--tensor-parallel` and `--pipeline-parallel`, FSDP gathers only the tensor slice of a block assigned to its stage and shards gradients and optimizer state across the data axis. CUDA can use BF16 for compute with FP32 gradient reduction and AdamW state.

## Verify locally

Use Python 3.11, PyTorch 2.15.0 and NumPy 2.3.5. PyTorch distributed uses NumPy for internal serialization. The local proof uses CPU and Gloo.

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
