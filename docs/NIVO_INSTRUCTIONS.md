# Nivo instruction following and conversation pilot

The 1.09M-parameter model improved from 1,497 to 1,943 exact answers on 2,281 regression prompts. For the three target areas, the refined checkpoint is the stronger candidate for further experiments. On a separate set written after training it handled 142 of 160 price requests across eight languages and completed 25 of 66 conversations. It missed all 40 newly worded list programs.

Keep the first pass for comparison. Between passes, new equation substitutions fell from 38/40 to 23/40 and the earlier development suite fell from 1,337/1,349 to 1,311/1,349. Reversing the order of old and new values still changes the answer. Neither checkpoint is ready to replace a general chat model. The experiment leaves the app and its default weights unchanged.

## Scope

The CPU pilot continues the 1,091,232-parameter decimal model at its original 192-token context. All inference uses the same architecture and 8,192-entry v3 vocabulary. Training verifies that the parent file and tokenizer state remain unchanged. There are no extra inference rules for test tasks.

The corpus has 22,304 distinct supervised conversation contexts. Comparing normalized contexts against both earlier numeric recipes identifies 13,239 new ones and 9,065 retained for rehearsal. All new examples were authored and expanded locally. No private chat logs or new external corpora were used.

| New training contexts | Count |
| --- | ---: |
| Eight-language instructions | 4,608 |
| Python and engineering equations | 6,264 |
| Preference changes | 864 |
| Corrected readings | 1,152 |
| Topic-dependent follow-ups | 216 |
| Starter variants | 135 |

The trainer separates 818 validation contexts. It excludes 26, 39, 55 and 71 from training for validation, and reserves 16, 64, 21, 34, 46, 57, 68, 79, 83 and 92 for the evaluation tasks. Training can reuse individual names or canonical answers, but evaluation holds out preference pairs, complete prompts and the wording of numeric instructions. For multilingual and new code prompts, the split check also masks numbers to reject the same prompt template with different constants. There is no claim that prior tokenizer fitting or general pretraining never encountered these values.

The earlier regression sets motivated the new exercises. Even the new prompts cover related tasks and share vocabulary with training. These exercises measure narrow instruction following and transfer. They do not establish general software engineering skill, conversational fluency or safety for deployment.

The first checkpoint copied the one-number instructions reliably but struggled with corrections. The follow-up includes 11,275 distinct contexts, with more changes, reversals, preference wording and short programming prompts. Validation uses the exact same 818 contexts for both runs. No updates were made after the second pass. The extra prompts in the draft's probe.py were written after both checkpoints had been saved.

## Measured transfer

Every score in this section requires the complete reference token sequence and an end token. Cached greedy generation from the prompts alone agreed with the full causal exact-match counts for every group. Reference replies from earlier turns are supplied in these checks. The following sections report separate tests of generated history and order sensitivity.

| Check | Decimal | First pass | Refined |
| --- | ---: | ---: | ---: |
| Earlier development suite | 1300/1349 | 1337/1349 | 1311/1349 |
| Earlier independent wording audit | 101/190 | 164/190 | 164/190 |
| Original eight-language number tasks | 0/160 | 91/160 | 116/160 |
| New multilingual wording and formats | 0/320 | 120/320 | 147/320 |
| New Python and equation wording | 95/190 | 170/190 | 173/190 |
| New dialogue prompts | 1/72 | 16/72 | 32/72 |
| All regression prompts | 1497/2281 | 1898/2281 | 1943/2281 |

### Multilingual detail

Each language has ten original copy prompts and ten updates. The forty new requests per language ask for a copy, a newer value, an earlier value or square brackets. All use the same ten held-out two-digit numbers. Exact digit replies in these prompts cannot establish conversational fluency.

| Language | Original baseline | First pass | Refined | New baseline | First pass | Refined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 0/20 | 12/20 | 16/20 | 0/40 | 10/40 | 13/40 |
| Hindi | 0/20 | 19/20 | 20/20 | 0/40 | 10/40 | 18/40 |
| Marathi | 0/20 | 10/20 | 10/20 | 0/40 | 11/40 | 12/40 |
| Tamil | 0/20 | 10/20 | 20/20 | 0/40 | 20/40 | 20/40 |
| Malayalam | 0/20 | 10/20 | 10/20 | 0/40 | 20/40 | 20/40 |
| Arabic | 0/20 | 10/20 | 10/20 | 0/40 | 25/40 | 30/40 |
| Japanese | 0/20 | 10/20 | 10/20 | 0/40 | 11/40 | 15/40 |
| Chinese | 0/20 | 10/20 | 20/20 | 0/40 | 13/40 | 19/40 |

### Programming, substitution and conversation

These scores overlap the totals above. Scalar and affine outputs also undergo restricted arithmetic checks. The list outputs are compared with reference syntax trees. The evaluator never executes generated code. Equation tasks require ordered substitution without calculating the numerical answer.

| Check | Decimal | First pass | Refined |
| --- | ---: | ---: | ---: |
| Earlier scalar Python | 29/30 | 30/30 | 30/30 |
| Earlier two-step Python | 0/20 | 20/20 | 20/20 |
| Earlier list programs | 60/80 | 80/80 | 80/80 |
| Earlier substitutions | 11/40 | 20/40 | 20/40 |
| Earlier voltage corrections | 1/20 | 14/20 | 14/20 |
| New scalar Python | 25/30 | 20/30 | 30/30 |
| New two-step Python | 20/40 | 40/40 | 40/40 |
| New list programs | 50/80 | 72/80 | 80/80 |
| New substitutions | 0/40 | 38/40 | 23/40 |
| Voltage corrections | 1/20 | 9/20 | 14/20 |
| Preference changes | 0/46 | 5/46 | 12/46 |
| Follow-up advice | 0/6 | 2/6 | 6/6 |
| Starter replies | 8/9 | 9/9 | 8/9 |
| Additional starter wording | 21/27 | 26/27 | 21/27 |
| Prior list tasks | 207/224 | 224/224 | 209/224 |
| Prior two-step Python | 72/84 | 84/84 | 84/84 |
| Prior corrections | 28/28 | 28/28 | 28/28 |
| Legacy scenarios | 16/22 | 15/22 | 14/22 |
| Original two-digit failures | 68/68 | 68/68 | 68/68 |
| Reserved values | 170/170 | 170/170 | 167/170 |

## Model-generated history

The model starts from the first user message. Its own generated answers go into later turns. User messages stay fixed. A correct last reply can follow a wrong earlier reply. A context overflow or missing end token within 64 generated tokens fails the dialogue. These tests exercise the offline model. They do not test the deployed chat service.

| Dialogue | Last baseline | First pass | Refined | All turns baseline | First pass | Refined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Corrections | 1/20 | 9/20 | 14/20 | 1/20 | 9/20 | 14/20 |
| Preferences | 0/46 | 4/46 | 12/46 | 0/46 | 1/46 | 12/46 |
| Follow-up advice | 0/6 | 2/6 | 6/6 | 0/6 | 2/6 | 6/6 |
| Prior wording audit | 1/20 | 14/20 | 14/20 | 1/20 | 14/20 | 14/20 |

## Order sensitivity and alternative Python wording

The number requests describe seat changes. Each pair asks for the same current seat in both orders. The Python tasks use increase, decrease and strict list filters. These prompts were withheld from training. Results from the first pass informed the choice to include both presentation orders in the refinement.

| Check | Decimal | First pass | Refined |
| --- | ---: | ---: | ---: |
| Previous seat first | 0/80 | 11/80 | 52/80 |
| Current seat first | 0/80 | 47/80 | 30/80 |
| Alternate Python wording | 12/60 | 29/60 | 30/60 |

## Optimization record

The run used seed 42, 1,500 AdamW steps, 16 rows per batch, an initial rate of 0.00055, a cosine schedule to 10%, masked supervised projection and a 0.04 training-only numeric attention term. There were 337,070 supervised tokens across sampled updates. The validation loss is token-weighted cross-entropy without the attention term. The refinement resumed from the first checkpoint with a fresh optimizer for 600 steps at an initial rate of 0.0004. Both checkpoints are from the fixed last step of each pass.

| Step | Validation loss |
| ---: | ---: |
| 0 | 1.91823 |
| 300 | 0.32906 |
| 600 | 0.20206 |
| 900 | 0.16349 |
| 1200 | 0.12788 |
| 1500 | 0.12270 |

| Refinement step | Validation loss |
| ---: | ---: |
| 0 | 0.12270 |
| 300 | 0.04918 |
| 600 | 0.04309 |

- Parent SHA-256 c8a5acdd6e844b9241804b702fcbc3f45334b7099b239b364146094e59cdda33
- First pass SHA-256 38885508352a98eceb1e1781a61cc8813ed5c865028e65c6f9927c0a067a91f9
- Refined data SHA-256 3ca2fea5f6a3212d5ea48be8aa6a8ca2f27ce59a51a5b49da4b822ab662e7885
- Refined SHA-256 cccac0aa23a6e75b47cf8523bb9d1fd4ad3cc6dc299aec3ff841e4359e7c865d
- Training data SHA-256 fbd04491fbc5bc31f4a9d1984b650155f3bfd438feeb4f0f0324b65797af223d
- Validation data SHA-256 5c8c4cb53ab1bda8a3de3553001f0b75821425580af8c8624ed52cc9eb304836

## Fresh prompts written after both training runs

These cases use different wording from the regression suite and were checked for exact prompt overlap with both new recipes, validation, the regression prompts and the order challenge. They reuse the reserved numbers and some familiar answers. All updates here put the latest price second. The dialogue evaluation uses the model's own earlier turns. There are 46 preference changes and 20 voltage corrections. A conversation earns full credit only if all three replies match, including the acknowledgments.

| Check | Decimal | First pass | Refined |
| --- | ---: | ---: | ---: |
| Report displayed price | 0/80 | 80/80 | 80/80 |
| Report changed price | 0/80 | 26/80 | 62/80 |
| Multiply then add or subtract | 20/20 | 20/20 | 20/20 |
| Count or sum filtered elements | 0/40 | 0/40 | 0/40 |
| Conversations, last turn | 0/66 | 18/66 | 25/66 |
| Conversations, every turn | 0/66 | 18/66 | 25/66 |

The refined checkpoint handled all ten price updates each in English, Hindi, Marathi and Arabic, nine in Tamil, eight in Japanese, five in Chinese and none in Malayalam. Even for the same language, different tasks yield very different results. The original update test scored zero of ten in Marathi, Malayalam, Arabic and Japanese.

All 40 new list answers also failed syntax-tree comparison. This rules out differences in whitespace alone. It does not establish that every program is functionally wrong. The comparison does not accept every equivalent algorithm. A next experiment should diversify the vocabulary and word order of list operations, vary the position of the corrected value across languages, and test previously unseen families of requests. Keep a new independent set aside before changing training again.

## Run locally

Use Python 3.12 and the existing CPU model dependencies at the repository root. The published measurements used PyTorch 2.15.0+cpu with one thread. Start from the trusted decimal checkpoint from the prior [numbers experiment](NIVO_NUMBERS.md). The training script refuses to overwrite the parent or an existing output directory. Use fresh paths and verify downloaded files against SHA256SUMS.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PARENT=/path/to/nivo-decimal.pt
python -m medha_local_llm.nivo_instructions "$PARENT" --evaluate before.json
python -m scripts.audit_nivo_instructions "$PARENT" > own-before.json
python -m medha_local_llm.nivo_instructions "$PARENT" --out run --steps 1500 --learning-rate 0.00055
python -m medha_local_llm.nivo_instructions run/nivo-instructions.pt --evaluate after.json
python -m scripts.audit_nivo_instructions run/nivo-instructions.pt > own-after.json
python -m medha_local_llm.nivo_instructions run/nivo-instructions.pt --out refine --refine --steps 600 --learning-rate 0.0004
python -m medha_local_llm.nivo_instructions refine/nivo-instructions.pt --evaluate final.json
python -m scripts.audit_nivo_instructions refine/nivo-instructions.pt > own-final.json
python -m unittest medha_local_llm.tests.test_nivo_instructions
```

A draft release holds both checkpoints, aggregate scores and checksums. Only load trusted checkpoints. The main metrics use strict token equality and EOS. The supplemental 160-prompt script in the parent draft uses a 16-token cap and compares stripped text, also requiring EOS. Its two output pairs per language report exact responses and target mentions for copying and updates. No raw generated replies are logged.

The draft includes the first pass as nivo-instructions.pt, the second pass as nivo-refined-instructions.pt, and a joint report in nivo-instruction-scores.json. For the late check, save the draft's probe.py at the repository root. Run it there with the three checkpoint paths in chronological order. The script uses aggregate metrics without logging generated answers.
