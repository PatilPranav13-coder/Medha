# Nivaru 1T: dense, from-scratch research design

The 1T design continues Nivaru’s native decoder and ByteBPE design. The preset is designed for random initialization from scratch. The [distributed trainer](MEDHA_DISTRIBUTED_TRAINING.md) has small-scale CPU validation. A trained 1T checkpoint and full-scale GPU measurements are pending.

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

## Layer and cache audit

Run `python -m medha_local_llm.research_1t --audit-layers` to check all 128 decoder blocks, the nine parameter shapes in each block, the final normalization and the tied vocabulary weights. The audit runs a 4,095-token prefill and a one-token cached continuation on the metadata device. It verifies cache and logits shapes at the 4,096-token context limit. This checks the architecture and allocates no weight values.

The CUDA attention path now passes unrepeated grouped keys and values to PyTorch SDPA. Supported fused kernels can consume that layout directly. Cached single-token decoding can attend to every available key and skips constructing an all-true mask. CUDA numerical parity and throughput still need a GPU run. The model card tracks the separate question of which weights exist.

One CUDA device can verify the attention operator before cluster access. The probe uses the actual head dimensions of one rank in the TP=8 layout, compares against explicitly repeated keys and values, and records maximum error for prefill, cached multi-token continuation, and cached single-token decode. It uses synthetic activations without loading or training any weights.

```sh
python -m medha_local_llm.attention_probe --device cuda --dtype bfloat16 --tokens 4096 --tp 8
```

Run with `--device cpu --dtype float32` to check the CPU path. The device is recorded in the output. CPU success leaves CUDA parity pending.

## What must exist before a 1T run

1. Qualify the [distributed trainer](MEDHA_DISTRIBUTED_TRAINING.md) on a GPU cluster with tensor and pipeline parallelism, tied embeddings, and sharded model and optimizer state.
2. Verify a small multi-device run against unsharded reference outputs and gradients. Test tied embeddings, restart after a failed rank, streaming data-position recovery, and sharded save/restore. Measure peak memory and sustained tokens per second on the actual interconnect before planning scale.
3. Build a rights-cleared, deduplicated corpus and an independent evaluation set with scientific methods, evidence-grounded paper questions, and checked engineering calculations and units. Keep the existing Nivaru 1B model as the first benchmark to measure whether scale earns its cost. Neither parameter count nor a successful training smoke test establishes research quality.
