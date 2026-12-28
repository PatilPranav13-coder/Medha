# Nivaru 1T: dense, from-scratch research design

The 1T design continues Nivaru’s native decoder and ByteBPE design. It is a separate model to initialize from random weights, not a conversion of a 1B checkpoint or an imported model. The 1B trainer and launch branch are unchanged. This branch supplies a verified architecture and a capacity calculator, not trained weights or a distributed training runtime.

| Component | 1T preset |
| --- | ---: |
| Unique trainable parameters | 1,001,103,584,256 |
| Dense decoder blocks | 128 |
| Hidden width | 27,648 |
| Query / key-value heads | 216 / 24 |
| Head dimension | 128 |
| SwiGLU intermediate width | 73,728 |
| Vocabulary / configured context | 32,768 / 4,096 |
| BF16 weights alone | 2.002 TB decimal |

This is dense, not mixture-of-experts: there is no sparse expert routing. The input embedding and output head share one weight logically. The calculator counts a physical copy at both ends of a multi-stage pipeline. A real runtime must synchronize those copies' initialization and gradients; failing to do so would change the architecture.

## Inspect without allocating weights

```sh
python -m medha_local_llm.research_1t
python -m medha_local_llm.research_1t --tp 8 --pp 16 --shard 8 --gpu-gib 80
```

The first command constructs the actual PyTorch module on the metadata-only device and counts unique tensors. The second also checks a hypothetical layout: eight-way tensor parallelism, 16 pipeline stages, and eight-way fully sharded data parallelism. It estimates the most heavily loaded stage, not a cluster recommendation. The estimate divides 16 bytes per parameter (FP32 weights, gradients, and two AdamW moment buffers) ideally across the relevant ranks. It omits activation memory, logits, unsharded states, parameter all-gathers, communication buffers, allocator overhead, and spare capacity. It can **rule out** a layout that fails this floor, not confirm a layout that clears it. It exits with status 2 for a rejected layout.

## What must exist before a 1T run

1. Implement and test tensor and pipeline parallel execution for Nivaru's projections and tied embedding, plus fully sharded model and optimizer state. Never use the single-device 1B entry point or gather a full checkpoint onto one host. A viable design can build on [PyTorch tensor parallelism](https://docs.pytorch.org/docs/stable/distributed.tensor.parallel.html), [pipeline parallelism](https://docs.pytorch.org/docs/stable/distributed.pipelining.html), [FSDP2](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html), and [Distributed Checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html). Pin and test a specific runtime before using it.
2. Verify a small multi-device run against unsharded reference outputs and gradients. Test tied embeddings, restart after a failed rank, streaming data-position recovery, and sharded save/restore. Measure peak memory and sustained tokens per second on the actual interconnect before planning scale.
3. Build a rights-cleared, deduplicated corpus and an independent evaluation set with scientific methods, evidence-grounded paper questions, and checked engineering calculations and units. Keep the existing Nivaru 1B model as the first benchmark to measure whether scale earns its cost. Neither parameter count nor a successful training smoke test establishes research quality.
