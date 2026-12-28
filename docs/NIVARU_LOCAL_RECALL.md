# Nivaru multilingual recall and CPU decoding

This continuation of the [100-layer CPU experiment](NIVO_100_LAYERS.md) keeps the historical Nivo checkpoint names. All 100 decoder blocks, the 96-wide hidden state, the 8,192-token v3 vocabulary and the 192-token context remain. The selected model contains 11,339,418 parameters. It is an experimental checkpoint for offline evaluation. Production configuration is unchanged.

## What changed

* We trained the last two decoder blocks for 320 AdamW updates with a batch size of 16 and initial learning rate 0.00016. We cached causal features from the first 98 frozen blocks. The 2,598 distinct conversations and instructions supplied 49,463 supervised target tokens.
* We trained a multilingual spelling selector for 500 updates on 372 distinct questions and 2,774 source messages. It predicts whether the user wants the original or revised value, or neither. A second scorer uses the characters around each candidate, including short spans within unsegmented Han text. It can copy an exact spelling from the preceding two user turns when the joint probability reaches 0.85.
* We tested five fractions of the decoder weight change on all 1,026 validation examples. We selected the lowest token-weighted loss before adding the final extraction component. Validation loss here measures only the decoder. The training and validation sets come from local, synthetic exercises. No user conversations were collected.
* We trained a first-turn selector for 450 updates on 439 distinct instruction patterns, including 98 negatives. It predicts whether to copy one of up to three numeric or quoted fields and whether to surround it with punctuation. It abstains below 0.90 joint probability. This teaches short extraction tasks. It does not perform arithmetic or validate real-world facts.

Both selectors modify next-token probabilities only while the generated prefix agrees with the proposed copy. Encode role-tagged turns through `vocab.encode_chat(history, add_assistant_prompt=True)` with application-controlled roles. The selectors exclude tool and system content. Pass the conversation history to enable name recall. The checkpoint format remains backward compatible for readers using the new code.

## Validation and the rename

The two runs used the same parent. The change from Nivo to Nivaru in 15 assistant replies was the only difference between their training corpora. All validation prompts and targets were identical. The historical run reproduced the original intermediate and final file hashes, including the selected checkpoint's SHA-256.

| Starter replies | No update | 25% | 50% | 75% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Nivo | 0.078468 | **0.078025** | 0.078519 | 0.080471 | 0.084783 |
| Current Nivaru | **0.078468** | 0.078554 | 0.079706 | 0.082503 | 0.087854 |

The lowest observed loss used 25% of the original run's update. We kept both newly trained selectors. The current-starter comparison kept the original decoder with both new selectors. These small loss differences were used for selection and are not independent evidence of performance. The research weights may still produce the historical name.

## Evaluation

Each conversation uses greedy generation with the model's own previous responses. A complete match requires every turn and end token to be correct. In the original local-spelling probe, 14 of 16 final names were right while only 11 complete conversations matched. In the additional local-name probe, 29 of 32 final names were right and 25 conversations matched.

| Task | Cases | Parent | Current starter | Selected |
| --- | ---: | ---: | ---: | ---: |
| Rephrased questions | 16 | 5 | 15 | 15 |
| Local spellings | 16 | 1 | 9 | 11 |
| Additional local names | 32 | 2 | 23 | 25 |
| Additional paraphrases | 32 | 8 | 20 | 20 |
| New spelling and question together | 32 | 0 | 14 | 15 |
| Additional number instructions | 64 | 1 | 32 | 32 |
| Multilingual instructions (reference history) | 320 | 120 | 256 | 257 |
| Original unfamiliar names | 64 | 64 | 64 | 64 |
| Familiar names | 192 | 192 | 192 | 192 |
| Other unfamiliar names | 128 | 124 | 124 | 124 |
| Earlier English conversations | 66 | 40 | 32 | 32 |
| Other dialogues | 72 | 40 | 63 | 64 |
| Tutoring | 16 | 15 | 15 | 15 |
| Under and over list programs | 120 | 120 | 120 | 120 |
| Earlier list programs | 120 | 120 | 120 | 119 |
| Equations | 80 | 74 | 74 | 74 |

The additional probes change names, phrasing, or both. The 32-case probes use two names per language in both orders. Scores within each family are correlated. Some evaluation failures informed development. We held the original questions and additional name pairs apart from the training examples. The tests cover English, Hindi, Marathi, Tamil, Malayalam, Arabic, Japanese and Chinese.

The selected checkpoint scored eight fewer correct English conversations and one fewer correct list program than the parent. Strict under/over comparisons stayed at 120/120, and equation substitutions stayed at 74/80. This build remains a research candidate.

The 320-case instruction suite covers copying numbers, selecting an earlier or revised value, and square brackets. The additional 64 cases use new wording for two of those tasks. In a separate English check written after fitting, formatting quoted words improved from 0/16 to 12/16 and selecting a requested label from three improved from 0/12 to 8/12. This is limited evidence about structured responses. Broader language and reasoning ability remains unmeasured.

The spelling selector abstained on all 60 development negatives. The field selector activated on 1/20 unrelated requests. These measure accidental copies and do not assess whether the complete model answered those questions correctly. Do not use the pilot for high-stakes decisions.

With fixed reference histories, exact final replies across the 2,281-case regression suite changed from 1,954 to 2,123. The separate 220-case ordering and wording challenge changed from 108 to 107. The 190-case coding check scored 190/190 compared with 190/190 previously. Earlier number-only tasks scored 131/160 compared with 122/160. We remeasured the parent and both candidates on the same post-rename fixtures. The earlier report used older starter answers. Some prompts overlap with the conversation audits. Do not sum the totals.

## CPU cost

The 100-block float32 CPU generation path reuses rotary factors across layers, allocates a bounded per-request cache, projects only the last position and parses trusted copy plans once per request. All layers remain active. The reference path handles other devices, non-default cache precision, prefix sharing and older PyTorch without functional RMSNorm. Set `fast_cpu=False` in `model.generate` to request the reference implementation.

On the same selected checkpoint, median latency for prompt processing and 16 generated tokens was 939.5 ms with the reference path and 759.3 ms with the optimized path, a 19.2% reduction. All 24 paired outputs matched token for token. The benchmark used a single CPU thread, warmed up both paths and alternated their order across three trials per language. Timing excludes model loading. That run shared the CPU with test jobs. After those jobs finished, another 24 pairs matched exactly. Median latency then fell from 883.2 to 469.6 ms (46.8%). The observed reduction therefore varied from 19.2% to 46.8% across these two runs. This result does not guarantee identical sampling or the same speedup on other hardware.

## Reproduction

The unpublished draft contains the selected weights, `nivaru-local-scores.json`, checksums and supplemental probes. Run `sha256sum -c SHA256SUMS` in the download directory. Use trusted checkpoints and fresh output paths. The parent is in the previous unpublished draft. The original runs used PyTorch 2.15.0+cpu, seed 42 and one thread per process. Numerical results and serialization can vary across environments.

| File | SHA-256 |
| --- | --- |
| `nivo-100-blocks.pt` | `0559f5867176a9268f256979888572d551407228356d3c95f8a1a9e8bf163d40` |
| `nivo-100-local.pt` | `9e29253740017c8a8e83059c9673ff5994a3ce8d075451529c0d5d492c396921` |

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m medha_local_llm.train_local nivo-100-blocks.pt --out continued --legacy-starter
python -m medha_local_llm.train_spans continued/nivo-local.pt --out spans.pt
python -m medha_local_llm.blend_local nivo-100-blocks.pt spans.pt --out blended.pt
python -m medha_local_llm.train_fields blended.pt --out nivo-100-local.pt
python -m unittest medha_local_llm.tests.test_local
python -m scripts.audit_depth nivo-100-local.pt
python -m scripts.audit_local nivo-100-local.pt
python -m scripts.bench_local nivo-100-local.pt
```

Omit `--legacy-starter` to use the current branding in the starter data. Run both audits on the parent to compare. With the repository root on PYTHONPATH, run `python novel.py nivo-100-blocks.pt nivo-100-local.pt`, `python neg.py nivo-100-local.pt` and `python transfer_probe.py nivo-100-blocks.pt nivo-100-local.pt` from the draft files.
