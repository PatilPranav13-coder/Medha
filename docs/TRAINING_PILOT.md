# Native scientific CPU training pilot

On 30 November 2026 a freshly initialized Medha decoder ran its native pretraining pipeline on CPU. The model trained in this pilot has **43,168 unique learned parameters**. It has two decoder layers, width 32, four query heads, two KV heads, a 128-token context and tied embeddings. Its 384-token BPE vocabulary was learned from the training split.

## Corpus

The corpus generator writes original synthetic notes with local-use provenance, content hashes and family identifiers. The 128 training notes cover grid area, steady travel, sensor sampling intervals and counting-fixture capacity. The 64 validation notes cover gear ratios and displacement midpoints. No document family crosses partitions. Repeated numeric variants test whether the pipeline can learn on a tiny synthetic corpus. They provide little evidence about reasoning across scientific disciplines.

| Split | Families | Documents | Prepared tokens |
| --- | ---: | ---: | ---: |
| Training | 4 | 128 | 15,211 |
| Validation | 2 | 64 | 9,867 |

The generated LF-encoded JSONL has SHA-256 `386fbd6940335b8cb51ea7449f64bfa5c1288848222ee7bdbb4063e4ed1fd66e`. The data preparer rejects repeated record IDs, exact documents and known duplicate clusters spanning splits. Validation records do not contribute to BPE learning.

## Reproduce the run

Run these commands from the repository root in PowerShell with its CPU PyTorch environment active. Use a new output directory for each replay. During the recorded run, a local monitoring wrapper invoked the native trainer with the flags below and checked the operating system's peak process working set every 100 ms against a 512 MiB budget.

```powershell
$run = "reports/science-pilot-20261130"
python scripts/pilot_corpus.py --out "$run/notes.jsonl"
python -m medha_local_llm.prepare_1b --input "$run/notes.jsonl" --out "$run/data" --vocab-size 384 --sample-bytes 262144
$opts = @("--data", "$run/data", "--preset", "tiny", "--device", "cpu", "--sequence", "128", "--micro-batch", "2", "--accumulate", "1", "--warmup", "8", "--schedule-steps", "96", "--save-every", "24", "--eval-batches", "8", "--seed", "7", "--no-activation-checkpointing")
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python -m medha_local_llm.pretrain_1b @opts --steps 48 --checkpoint "$run/training-step48.pt"
python -m medha_local_llm.pretrain_1b @opts --steps 96 --resume "$run/training-step48.pt" --checkpoint "$run/training.pt" --export "$run/model.pt"
python -m scripts.pilot_baseline --data "$run/data" --checkpoint "$run/model.pt" --sequence 128 --micro-batch 2 --eval-batches 8 --seed 7
python -m evals.capability.research_1b --checkpoint "$run/model.pt" --out "$run/research-eval.json"
python -m medha_local_llm.research_1t
```

The `--steps` argument is the absolute step target. The second invocation loads weights, AdamW optimizer state, sampling state and the learning-rate schedule settings from step 48. The trainer draws windows with replacement. Each optimizer step uses 256 next-token targets, so tokens seen includes repeats. Each reported validation loss is the mean cross-entropy on the same seeded sample of 2,048 held-out targets.

## Measured results

The CPU training environment used PyTorch 2.15.0+cpu. Both processes finished under the 512 MiB target. Their peak working sets were 207,097,856 bytes and 242,495,488 bytes respectively. The second process reported a restored starting step of 48.

| Optimizer step | Tokens seen | Held-out loss (nats/token) |
| ---: | ---: | ---: |
| 24 | 6,144 | 5.663878 |
| 48 | 12,288 | 5.444518 |
| 72 | 18,432 | 5.340656 |
| 96 | 24,576 | 5.303876 |

The exported checkpoint reloaded in a fresh Python process, counted **43,168** unique parameters and reproduced the final loss of **5.303876 nats/token**. An add-one-smoothed unigram fitted to the training token counts achieved **4.036780 nats/token** on exactly the same validation targets. Lower loss is better. Despite the improvement over the course of the pilot, the model scored worse than this simple baseline.

The native evidence-and-units evaluation scored **0/12**. All 12 generations failed the required JSON format. The run records no successful answers for evidence selection, unit arithmetic or abstention. The 128-token checkpoint also restricts the amount of evaluation prompt the native adapter can retain.

| Local artifact under `reports/science-pilot-20261130/` | Bytes | SHA-256 |
| --- | ---: | --- |
| `training-step48.pt` | 555,053 | `bd312a09e76943314cb71c18193eeba4ff8ba319c09c3e6f97ac715fa2a3adb7` |
| `training.pt` (resumable optimizer checkpoint) | 555,053 | `bdb28a92cb184aa1d8740c6536534687d7753aa0e039c6ebae61b8a5204266bc` |
| `model.pt` (model-only export) | 182,183 | `5868748789dde524834e7633fc5b04796aade1df3fb9255f4b41a5cafb7d9241` |

The checksums identify these local artifacts. The generator, native training command and verification command can be rerun from source. Generated corpora and binary weights stay under the ignored output directory.

## Longer run and engineering checks

A second run used the same initialization and a 512-step learning-rate schedule. It saved its optimizer at step 128 and resumed in a separate process. After 131,072 sampled training targets, the exported model reproduced **4.083744 nats/token** on the same 2,048 validation targets. The train-only unigram still scored better at **4.036780**.

| Step in the longer run | Held-out loss (nats/token) |
| ---: | ---: |
| 256 | 4.262059 |
| 384 | 4.126408 |
| 512 | 4.083744 |

Both the 96-step and 512-step exports scored **0/22** on the cross-sector engineering starter. Every answer failed the required JSON format. The adapter could fit only the last 96 prompt tokens after reserving room for the reply. A separate diagnostic gave the 96-step export three short questions that fit completely within its window (60, 62 and 62 input tokens). It answered **0/3** correctly.

To reproduce the second run, keep the prepared data and environment above and use a fresh set of output filenames.

```powershell
$longOpts = @("--data", "$run/data", "--preset", "tiny", "--device", "cpu", "--sequence", "128", "--micro-batch", "2", "--accumulate", "1", "--warmup", "8", "--schedule-steps", "512", "--save-every", "128", "--eval-batches", "8", "--seed", "7", "--no-activation-checkpointing")
python -m medha_local_llm.pretrain_1b @longOpts --steps 128 --checkpoint "$run/long-128.pt"
python -m medha_local_llm.pretrain_1b @longOpts --steps 512 --resume "$run/long-128.pt" --checkpoint "$run/long-train.pt" --export "$run/long-model.pt"
python -m scripts.pilot_baseline --data "$run/data" --checkpoint "$run/long-model.pt" --sequence 128 --micro-batch 2 --eval-batches 8 --seed 7
python -m evals.engineering --brain medha --model medha-tiny-science-pilot-512 --checkpoint "$run/long-model.pt" --out "$run/engineering-512.json"
```

The local 512-step model export is 182,183 bytes, SHA-256 `e28dedb226a02319527312d3b5eadf70e37bda3401de11482acc6a58ba4fd776`. The next training milestone needs context long enough for the entire test question, reviewed example solutions with units and evidence, and held-out problem families.

## Trillion-parameter target

The separate `research_1t` command instantiated the canonical architecture on the PyTorch metadata device and counted **1,001,103,584,256 unique trainable parameters**. Its BF16 weights alone would occupy **2,002,207,168,512 bytes**, approximately 2.00 TB decimal. The configured target has 128 layers, width 27,648 and a 4,096-token context. Training it requires a distributed runtime, a suitable compute allocation and a reviewed corpus at that scale. The checkpoint produced by the commands above belongs to the tiny CPU preset.
