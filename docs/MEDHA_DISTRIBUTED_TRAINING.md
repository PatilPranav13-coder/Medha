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

## Capacity to request for the full-shape trial

Checked against published provider documentation on 10 December 2026. Availability and total cost require an account-specific quote.

| Provider and layout | Published capacity and compute cost |
|---|---|
| Nebius AI Cloud, 32 eight-GPU H200 nodes | 256 H200 GPUs with 141 GB advertised per GPU. Nebius lists USD 5.40 per GPU-hour on demand, or USD 1,382.40 per cluster-hour at that rate. Request one InfiniBand fabric and enough quota or a reservation for DP=2, TP=8 and PP=16. [Rates](https://nebius.com/prices) · [InfiniBand fabrics](https://docs.nebius.com/compute/clusters/gpu) |
| Nebius AI Cloud, 16 eight-GPU B200 nodes | 128 B200 GPUs with 180 GB advertised per GPU. The USD 8.50 published on-demand GPU-hour rate comes to USD 1,088 per cluster-hour. This can test the full shape with TP=8, PP=16, and a trainer-state floor of 129.95 GiB per GPU. DP=1 leaves cross-replica sharding to a separate run. [Rates](https://nebius.com/prices) · [GPU platforms](https://nebius.com/compute) |
| AWS EC2 Capacity Blocks, 32 `p5e.48xlarge` nodes in Ohio or Oregon | 256 H200 GPUs with 141 GB advertised per GPU and up to 3.2 Tbps EFA per node. The published effective rate is USD 54.924 per node-hour, or about USD 42,182 for a 24-hour block at that rate. This layout exercises DP=2, TP=8 and PP=16. [Instances](https://aws.amazon.com/ec2/instance-types/p5/) · [Capacity Block pricing](https://aws.amazon.com/ec2/capacityblocks/pricing/) |
| CoreWeave, 16 HGX B200 nodes | 128 B200 GPUs with 180 GB advertised per GPU and a published on-demand rate of USD 115.04 per node-hour, or about USD 1,841 per cluster-hour. Ask for a single InfiniBand-connected allocation and confirm the billing minimum. This layout exercises the full model shape with DP=1. [Pricing](https://www.coreweave.com/gpu-cloud-pricing) · [Networking](https://www.coreweave.com/products/networking) |
| Lambda 1-Click Clusters | Dedicated InfiniBand clusters. Published H100 pricing lists 256 GPUs at USD 5.54 per GPU-hour with a two-week minimum. B200 clusters are also offered. The listed minimum makes this a longer validation or training option. [Cluster plans](https://lambda.ai/1-click-clusters) |

Ask Nebius for a short guaranteed allocation before using the on-demand rate to budget. The published regular-VM quotas are zero or unavailable for B200 and at most 32 H200 GPUs in the listed full-tier rows. Both layouts therefore need an account-specific quota exception or reservation. Its Capacity Advisor shows availability and quota by fabric. The reservation process goes through a Nebius manager. Request a simultaneous start, the billing minimum, and a shared storage quote. [Capacity Advisor](https://docs.nebius.com/compute/virtual-machines/capacity-advisor) · [Quotas](https://docs.nebius.com/compute/resources/quotas-limits) · [Reservations](https://docs.nebius.com/compute/virtual-machines/reservations)

Nebius documents that directory entries on its shared filesystem can be cached for up to 15 seconds. Before using it for DCP, verify on two nodes that readers see newly created checkpoint directories and renamed publication markers when expected. If visibility fails, use shared storage with stronger cross-node metadata consistency. [Storage consistency](https://docs.nebius.com/compute/storage/types)

Use AWS P5e as a reserved-capacity alternative for coverage of all three axes. The AWS CLI command below lists offerings without buying one. Confirm all 32 nodes in one allocation and check the total, including storage, taxes and fees, before booking. [Capacity Block request parameters](https://awscli.amazonaws.com/v2/documentation/api/latest/reference/ec2/describe-capacity-block-offerings.html)

```sh
aws ec2 describe-capacity-block-offerings --region us-east-2 \
  --instance-type p5e.48xlarge --instance-count 32 --capacity-duration-hours 24
```

On the chosen provider, first run a 1B CUDA step and restart on an eight-GPU node, then a multi-node job to verify NCCL over the fabric and access to the same checkpoint directory. For the full-shape trial, keep each TP group within one eight-GPU node. Start with a 128-token sequence, one microbatch, and a two-step schedule. Run step one, save, stop, and restart to complete step two. Record finite loss, maximum CUDA allocation, checkpoint size, and step time. Allow space for roughly 12 TB per full FP32 model-and-AdamW checkpoint plus filesystem overhead and room for multiple generations.
