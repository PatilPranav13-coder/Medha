# Nivaru 1B: from-scratch research track

See [native training and compatibility](NATIVE_TRAINING.md) for 32-bit token streams, tokenizer v2, document isolation, assistant-only supervision and CPU measurements.

This continues the native Transformer and ByteBPE tokenizer already in `medha_local_llm` on `launch/2027-01`. It does not import another model's weights or change the production brain. The existing small chat demo and checkpoints remain supported.

The native preset has **1,006,751,232 trainable parameters**: 38 layers, hidden width 1,536, 12 query heads, four key/value heads, tied 32,768-token embeddings, and a maximum context of 4,096 tokens. The sequence length in an actual run determines which lengths it has trained on. Count the real PyTorch parameters without allocating weights:

```sh
python -m medha_local_llm.research_1b
```

## Prepare the corpus

Use the repo's [pretraining JSONL schema](../datasets/medha_dataset_starter_pack/schemas/pretraining.schema.json) and [provenance rules](../datasets/medha_dataset_starter_pack/docs/LICENCE_AND_PROVENANCE.md). Scope the first corpus to rights-cleared scientific methods, verified math and units, and worked mechanical, electrical, civil, and materials fundamentals. Keep research-paper families, problem families, and near-duplicate clusters in the same split. Keep the original provenance and any required attribution ledger with the data, not just with the binary files.

Assign `dataset_split` explicitly. Before learning a tokenizer, the preparer checks every supplied split and shard for repeated IDs/content and known near-duplicate clusters crossing train, validation, or test. It rejects overlaps with held-out test material in either input order. Test rows contribute only temporary fingerprints to this check: their text never enters the tokenizer sample, training streams, or validation streams. Training and validation records require approval and any required attribution. The preparer stages the checked training and validation rows in temporary storage so later edits to the input files cannot bypass the preflight check.

ByteBPE merges are learned only from a bounded sample of **training** documents; order the start of your input to represent all intended domains. The output contains hashed, memory-mappable streams and counts by source. This does not automatically grant rights, discover every near duplicate, or verify that a worked solution is correct. Include all relevant held-out fingerprints/records in the preflight inputs; an evaluation set that is never supplied cannot be checked for overlap.

```sh
python -m medha_local_llm.prepare_1b --input /path/to/approved-science.jsonl --input /path/to/approved-engineering.jsonl --out /path/to/medha-tokens
```

If the tokenizer cannot reach 32,768 entries, enlarge or diversify the approved sample rather than borrowing a tokenizer. Keep data and checkpoints outside Git.

## Start from random weights and resume

Install the repo's existing PyTorch dependency with CUDA support. Run a short pilot on your target GPU before deciding on a long run. This pilot exercises the architecture and data path, not scientific capability:

```sh
python -m medha_local_llm.pretrain_1b --data /path/to/medha-tokens --checkpoint /path/to/medha-1b-train.pt --preset research-1b --device cuda --bf16 --sequence 512 --micro-batch 1 --accumulate 8 --steps 20 --warmup 10 --schedule-steps 100000 --save-every 10
```

The trainer uses PyTorch SDPA, gradient accumulation, activation recomputation, gradient clipping, a warmup/cosine schedule, and a fixed held-out sample. It hashes every input split before running. The checkpoint includes the optimizer, step, random-number states, and dataset identity. Resume with the same data and training settings, pass `--resume /path/to/medha-1b-train.pt`, and raise the absolute `--steps` target without changing `--schedule-steps`. Use `--export /path/to/medha-eval.pt` to write a separate weights-only export after the run.

This implementation targets a single GPU. The FP32 parameters, gradients, and two AdamW moment buffers alone occupy about 16 GB before activations, CUDA overhead, and temporary buffers. BF16 autocast reduces some compute and activation costs; it does not remove the FP32 optimizer state. Measure peak memory and tokens/second on the actual GPU and budget storage for a training checkpoint plus its temporary replacement. The CUDA path and billion-parameter training were not executed in the CPU test workspace.

## Measure capability before using it

Lower validation loss checks next-token learning, not reliable research. After pretraining, use only your own native checkpoint for domain instruction tuning. Curate separately reviewed answers with sourced claims, checked units and equations, correct assumptions, and examples where the right answer is “not enough evidence.” Never tune on the evaluation questions. For a first local smoke check of a model-only export:

```sh
python -m evals.capability.research_1b --checkpoint /path/to/medha-eval.pt --out reports/medha-1b/smoke.json
```

The 12 synthetic checks cover citations, units, numerical answers, scientific inference, and abstention. They are only a smoke test; held-out papers and expert-checked engineering problems are required before making quality claims. Verify citations against actual retrieved passages and significant calculations against trusted numerical or engineering tools. Do not use this model to sign off on engineering designs or safety-critical decisions.

Local verification: the native 39,520-parameter CPU fixture prepared a tokenizer and held-out data, trained from random initialization, saved and resumed, and reproduced the exact weights of an uninterrupted run. The full 1.007B parameter count was checked on PyTorch's meta device, not by training or serving that model.
