# Nivo v3 coding and engineering continuation

These CPU runs continued the [8k pilot](NIVO_TOKENIZER_V3.md) from its saved weights. The 1,091,232-parameter Transformer and its 8,192 token IDs stayed fixed in shape. We compared every saved vocabulary against the original and verified the parent and training corpus digests after each run.

## Generation results

Each entry is the number of exact greedy replies, including the final end token. A separate replay uses the KV cache and must agree with full-sequence scoring on the number of exact answers per group. Each column uses the same questions. Rereading the same 748 prompts is useful for regression testing. The questions include repeated tasks and changed wording, so these counts cannot estimate broad programming or engineering proficiency.

### Original development

| Task | Questions | Parent | 900 steps | +450 steps |
| --- | ---: | ---: | ---: | ---: |
| Starter chats | 9 | 6 | 5 | 5 |
| One-step Python | 6 | 6 | 6 | 6 |
| Rephrased Python | 6 | 6 | 6 | 6 |
| Equation setup | 68 | 68 | 68 | 68 |
| Rephrased equation | 68 | 18 | 68 | 68 |
| Reading recall in English | 34 | 34 | 34 | 34 |
| Reading recall in Hindi | 34 | 34 | 34 | 34 |
| **Total** | 225 | 172 | 221 | 221 |

### Original additional wording

| Task | Questions | Parent | 900 steps | +450 steps |
| --- | ---: | ---: | ---: | ---: |
| One-step Python | 6 | 2 | 6 | 6 |
| Equation setup | 68 | 51 | 68 | 68 |
| Reading recall in English | 34 | 34 | 34 | 34 |
| Reading recall in Hindi | 34 | 34 | 34 | 34 |
| **Total** | 142 | 121 | 142 | 142 |

### New combinations and wording

| Task | Questions | Parent | 900 steps | +450 steps |
| --- | ---: | ---: | ---: | ---: |
| One-step Python | 36 | 22 | 26 | 30 |
| Two-step Python | 51 | 0 | 26 | 48 |
| Equation setup | 204 | 72 | 204 | 204 |
| Measurements in reverse order | 68 | 14 | 68 | 68 |
| **Total** | 359 | 108 | 324 | 350 |

### Handwritten situations

| Task | Questions | Parent | 900 steps | +450 steps |
| --- | ---: | ---: | ---: | ---: |
| One-step Python | 6 | 0 | 3 | 5 |
| Equation setup | 16 | 0 | 4 | 15 |
| **Total** | 22 | 0 | 7 | 20 |

## Limits and interpretation

The refined checkpoint produced 733/748 exact answers, up from 401/748 for the parent and 694/748 after 900 steps. Python outputs passed the restricted functional probes on 36/111, 73/111 and 101/111 questions, respectively. The counts happened to match exact Python answers in these runs. Formula substitutions rose from 223/492 to 491/492. These totals include multiple variants of the same tasks.

The second pass helped two-step code and the handwritten questions most. It did not recover the drop from 6/9 to 5/9 on the starter chats. English and Hindi sensor recall stayed at 34/34 each across both wording sets. Keep the original pilot for comparison. The refined checkpoint is a candidate for further evaluation on coding and engineering.

- Original tasks cover simple Python functions and substitution into force, pressure, speed and voltage equations. Scoring expects the correct expression and unit. It does not test numerical evaluation or safety-critical design.
- The additional 359 prompts include held-out one-step functions, two-step functions of the form x times a scale plus or minus an offset, new question forms and reversed measurements. The 22 scenarios use independent wording and the same reserved targets. The initial results informed a second training pass. Treat all four sets as development evidence.
- The Python checker interprets a single return expression on five inputs (−7, −1, 0, 3 and 19). Only x, small integer literals, addition, subtraction and multiplication are allowed. It never executes generated code. Agreement on these inputs cannot prove correctness for all inputs.
- The generation scores cover a narrow synthetic task distribution. They provide no comparison with a commercial model. Neither checkpoint was deployed.

## Training and checks

Both runs used Python 3.12.14, PyTorch 2.15.0+cpu, one thread, seed 42, batch size 16 and a fresh AdamW optimizer per stage. The cosine schedule ends at 10% of each initial learning rate. Only original repository fixtures and locally authored examples were used for these steps. Private chats and external training datasets were excluded.

The first pass retained all 921 original training conversations. It added 336 one-step coding prompts, 402 two-step coding prompts and 2,816 equation prompts. The second pass kept that mix and added 105 one-step word problems, 402 two-step variants, 1,024 engineering situations and 135 starter replays. Repeated rows are intentional. The split reserves task values before expanding the language variants. Even the component operations in the two-step functions exclude the reserved one-step combinations. Training rejects overlapping questions and reserved coding or equation answers.

The supervised projection computes attention over every prompt and answer token. It skips the final vocabulary projection on ignored prompt and padding positions. Over one complete pass of the first training corpus, only 52,836 of 182,767 nonpadding input positions require logits. Tests compare logits, loss and gradients against the original dense calculation. This position count does not predict wall-clock speedup.

| Run | Examples | Steps | Initial rate | Supervised targets |
| --- | ---: | ---: | ---: | ---: |
| parent | 921 | 800 | 0.0015 | 143,089 |
| continued | 4,475 | 900 | 0.00065 | 169,958 |
| refined | 6,141 | 450 | 0.0004 | 90,432 |

## Check the signed-in prompt separately

The table above used direct prompts. To measure the [compact workspace prompt](NIVO_CHAT_PILOT.md#training-on-the-workspace-prompt), pass `--workspace-date 2026-12-27` to both evaluation commands. For training comparisons, run two continuations from the same source into separate directories. Give both `--batch-seed 42` and only the workspace run `--workspace-date 2026-12-27`. Compare the recorded batch-order digest and supervised target count. The original checkpoint keeps its tokenizer. A small CPU test exercises this path. The refined v3 checkpoint still needs a measured workspace run.

## Reproduce with the original pilot

Run from the repository root with the experimental CPU dependencies installed. Replace the parent path with your trusted v3 pilot. Use new output paths. The two checkpoints each bundle their own tokenizer. The performance report includes evaluation digests, counts and cross entropy without full prompts or completions.

```bash
PARENT=/path/to/nivo-v3.pt
python -m medha_local_llm.nivo_transfer "$PARENT" --evaluate before.json
python -m medha_local_llm.nivo_transfer "$PARENT" --out first --steps 900 --learning-rate 0.00065
python -m medha_local_llm.nivo_transfer first/nivo-transfer.pt --evaluate first.json
python -m medha_local_llm.nivo_transfer first/nivo-transfer.pt --out second --steps 450 --learning-rate 0.0004 --refine
python -m medha_local_llm.nivo_transfer second/nivo-transfer.pt --evaluate second.json
```

The release files are named `nivo-continued.pt` and `nivo-refined.pt` respectively. Exact serialized hashes may vary across platforms. Verify downloads against `SHA256SUMS`.

- Parent SHA-256 `edeffd1485eb49094ab60eecd791c36b3504ceffdbe245c754d65f2b19e2f81a`
- Continued SHA-256 `c49d1874b9801bb12ab42ec659b7709ad9bafb32051696c1a16f0d7a8f9b0490`
- Refined SHA-256 `65d51fd0e5303af24ac1493fbeab2155d948b4dd238ef26e46859b2bba75f38e`
