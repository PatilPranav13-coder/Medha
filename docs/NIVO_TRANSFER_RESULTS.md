# Nivo pilot for list programs, equation substitution and multilingual conversation

Both checkpoints solved the 40 previously failed list tasks and reached 40/40 on each of the two earlier equation checks. The first pass was strongest on reversed measurements (40/40) and questions stating the cutoff first (39/40). Those scores fell to 30/40 and 20/40 after the dialogue pass.

The dialogue checkpoint completed 67/192 familiar-name changes and 15/16 tutoring conversations across eight languages. It failed all 64 dialogues with names outside the exercise vocabulary, and all 24 English cases in the familiar-name set. Language-specific follow-up gains are limited to a narrow range of topics and responses.

The dialogue checkpoint also lost ground on multilingual number formatting, seat changes and earlier conversational starters (21/27 to 10/27). Across 2,281 regression prompts it gained only three exact answers over the parent. Keep both checkpoints for research. Further work should test copying unfamiliar words, varying comparison terms and retaining earlier skills on an independent evaluation set before deployment.

## What changed

This CPU experiment continues the [refined instruction pilot](NIVO_INSTRUCTIONS.md) with 1,091,232 parameters, a 192-token context and its original 8,192-entry decimal tokenizer. It does not change the app, sampling rules or production weights. It uses locally authored examples expanded from templates. No user transcripts or external datasets were added.

| Training source | Distinct examples |
| --- | ---: |
| Lists, including both directions of strict comparison | 5,472 |
| Engineering formula substitutions in both input orders | 4,608 |
| Name changes in eight languages | 2,304 |
| Two-turn lessons in eight languages | 256 |
| Rehearsal sampled from both earlier recipes | 7,535 |
| Total | 20,175 |

List questions pair sum, count, filtering and squaring with strict inequalities. The engineering answers substitute values into force, pressure, speed and voltage formulas without evaluating them. Matching pressures and speeds requires getting the numerator and denominator in order. Mirrored prompts in the training set teach the same expression with the two measurements reversed.

The continuation reserves the ten earlier two-digit test values and four different validation values. Neither the 40 failed questions nor their wording with different numbers is used for training. The original 40 list problems and 66 English dialogues match the parent release by SHA-256. These are regression examples because their failures informed training. The extra paraphrases and reversed measurements were written before fitting. They test related patterns. A passing score cannot establish general programming or engineering competence.

The model saw localized acknowledgments, corrections and advice. The name task requires a response after the user gives a name, a response to a change and a correct original or updated name. The primary test uses familiar spellings in held-out ordered pairs with different opening and recall questions. A separate check substitutes four names outside the training exercise. Each two-turn lesson asks for help with algebra or Python followed by the same follow-up question within that language. The expected advice depends on the topic.

The expanded validation set contains 1,026 examples, including the 818 from the parent and 208 new dialogues. Its losses can be compared within this run. They are on a different mix from the earlier report. Training and validation are checked for overlap at every supervised turn.

## Why a second pass

The first pass corrected the original list failures and both 40-question formula sets. It completed only 29 of 192 name dialogues and none of the 16 tutoring conversations. The earlier English check fell from 25 to 16 complete dialogues out of 66.

The chat training mask scores assistant content throughout a transcript but gives an explicit stop target only to its last reply. To teach the model where to stop at earlier turns, the dialogue recipe also trains on prefixes ending at each assistant response. It deduplicates shared prefixes and rejects conflicting intermediate answers. It adds greetings and lesson phrasings, retains a deterministic sample of single-turn practice, and includes all first-pass multi-turn examples. The second pass uses 16,012 distinct complete or partial chats. It keeps the same validation set.

The earlier results informed this refinement. The comparison includes a separate wording check with no training decisions based on its scores.
## Exact answers

Each score requires the entire reference reply and an end token. Greedy generation with the cache agreed with full-prefix scoring in every group. A matching list syntax tree also checks operation, strictness, comparison direction and threshold. Generated code is never executed. Equivalent programs with different algorithms can fail both metrics.

| Check | Parent | First pass | Dialogue pass |
| --- | ---: | ---: | ---: |
| Previous 40 failures | 0/40 | 40/40 | 40/40 |
| Previous 40 failures, syntax tree | 0/40 | 40/40 | 40/40 |
| Additional list wording | 37/40 | 40/40 | 40/40 |
| Additional list wording, syntax tree | 37/40 | 40/40 | 40/40 |
| Cutoff given first | 0/40 | 39/40 | 20/40 |
| Cutoff given first, syntax tree | 0/40 | 39/40 | 20/40 |
| Parent equation check (first pilot scored 38/40) | 23/40 | 40/40 | 40/40 |
| Earlier formula wording | 20/40 | 40/40 | 40/40 |
| Paired measurements, direct | 40/40 | 40/40 | 40/40 |
| Paired measurements, reversed | 34/40 | 40/40 | 30/40 |

## Conversations using generated history

Each dialogue starts from the first user message. Subsequent prompts use the model's actual replies. The user turns stay fixed. Every turn includes an end token and has a 64-token generation limit. The scores count entire conversations with all replies correct. The final-turn column also accepts correct endings after earlier mistakes. Exact reference wording is a strict requirement even when other natural responses are possible.

| Conversation | Parent, all | First, all | Dialogue, all | Parent, last | First, last | Dialogue, last |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar names | 0/192 | 29/192 | 67/192 | 3/192 | 35/192 | 78/192 |
| Other spellings | 0/64 | 0/64 | 0/64 | 0/64 | 0/64 | 0/64 |
| Tutoring | 0/16 | 0/16 | 15/16 | 0/16 | 0/16 | 15/16 |
| Previous English check | 25/66 | 16/66 | 29/66 | 25/66 | 19/66 | 31/66 |

Dialogue checkpoint, all replies correct

| Language | Name changes | Other spellings | Lessons |
| --- | ---: | ---: | ---: |
| English | 0/24 | 0/8 | 1/2 |
| Hindi | 7/24 | 0/8 | 2/2 |
| Marathi | 8/24 | 0/8 | 2/2 |
| Tamil | 8/24 | 0/8 | 2/2 |
| Malayalam | 12/24 | 0/8 | 2/2 |
| Arabic | 11/24 | 0/8 | 2/2 |
| Japanese | 10/24 | 0/8 | 2/2 |
| Chinese | 11/24 | 0/8 | 2/2 |

## Additional phrasing check

These prompts were written after both curricula were fixed. They use the words under and over for strict list filters, more conversational measurement descriptions, and new phrasings for all three user turns in each name dialogue. The quantities, task types, and expected answer formats remain familiar. No training decisions used these results.

| Check | Parent | First pass | Dialogue pass |
| --- | ---: | ---: | ---: |
| List programs | 0/40 | 10/40 | 20/40 |
| Substitutions | 40/40 | 40/40 | 40/40 |
| Name changes, all replies | 0/64 | 14/64 | 22/64 |
| Name changes, last reply | 1/64 | 16/64 | 23/64 |

## Regression checks

The first six categories below partition the same 2,281 prompts as the instruction pilot. Earlier assistant replies in these cases are supplied as reference context. The final three rows use the separate order and coding challenge.

| Check | Parent | First pass | Dialogue pass |
| --- | ---: | ---: | ---: |
| Early development suites | 1311/1349 | 1306/1349 | 1294/1349 |
| Earlier wording audit | 164/190 | 181/190 | 180/190 |
| Original multilingual numbers | 116/160 | 120/160 | 119/160 |
| Multilingual formats | 147/320 | 128/320 | 125/320 |
| Python and equation wording | 173/190 | 190/190 | 190/190 |
| English dialogue prompts | 32/72 | 29/72 | 38/72 |
| Total, 2,281 prompts | 1943/2281 | 1954/2281 | 1946/2281 |
| Old seat stated first | 52/80 | 41/80 | 33/80 |
| New seat stated first | 30/80 | 29/80 | 17/80 |
| Alternative Python wording | 30/60 | 44/60 | 43/60 |

## Training record

Both CPU runs used PyTorch 2.15.0+cpu, seed 42, AdamW, a batch of 16 and cosine decay. The first run started at 0.00042. The dialogue continuation started at 0.00038 with a fresh optimizer. Training scored assistant tokens and an end token plus a numeric attention term weighted at 0.04. The two runs saw 480,970 and 320,031 supervised token targets respectively. Validation excludes the attention term. Each run saves the last step.

| Pass | Step | Validation loss |
| --- | ---: | ---: |
| First | 0 | 1.94419 |
| First | 300 | 0.41988 |
| First | 600 | 0.28181 |
| First | 900 | 0.26098 |
| First | 1200 | 0.21624 |
| First | 1500 | 0.19176 |
| First | 1800 | 0.19193 |
| Dialogue | 0 | 0.19193 |
| Dialogue | 300 | 0.13587 |
| Dialogue | 600 | 0.12619 |
| Dialogue | 900 | 0.11226 |
| Dialogue | 1200 | 0.10976 |
| Dialogue | 1350 | 0.11046 |

| Asset | SHA-256 |
| --- | --- |
| Parent | `cccac0aa23a6e75b47cf8523bb9d1fd4ad3cc6dc299aec3ff841e4359e7c865d` |
| First corpus | `a76efc9d303c30c2fba4e0525ca87b329cc7f589cbb6de16b88ee4290555aef9` |
| First weights | `ebe850908fa419fbe436de3bebc8438c2633a56f95e79d579aea9a7d8d7bc9f5` |
| Dialogue corpus | `cd37e6a9d688cfcf1947565594703b5e8ab85b4e0ef0c65e978f9876651c464b` |
| Shared validation corpus | `ece3514a4fb50cc89594b5857079ba3e65c58f1b233bc698f4e6d2e38b6ecaca` |
| Dialogue weights | `938e2c3ca67491bd9b44086023f8fd3d156c705a472db101f0c176fb945fc7df` |

## Reproduce the pilot

From the repository root, use Python 3.12 and the existing PyTorch CPU dependencies. Keep the parent and output directories separate. Verify the parent digest above. Use a fresh output directory for each experiment. The trainer refuses to overwrite an existing directory.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
parent=/path/to/nivo-refined-instructions.pt
python -m medha_local_llm.nivo_instructions "$parent" --out run --transfer --steps 1800 --learning-rate 0.00042

python -m medha_local_llm.nivo_instructions run/nivo-instructions.pt --out turns --dialogue --steps 1350 --learning-rate 0.00038

for stage in before first after; do
  weights="$parent"
  if [ "$stage" = first ]; then weights=run/nivo-instructions.pt; fi
  if [ "$stage" = after ]; then weights=turns/nivo-instructions.pt; fi
  python -m medha_local_llm.nivo_instructions "$weights" --evaluate "$stage-reg.json"
  python -m scripts.audit_transfer "$weights" > "$stage-audit.json"
  python -m scripts.audit_nivo_instructions "$weights" > "$stage-own.json"
done
python -m unittest medha_local_llm.tests.test_transfer_data
```

The unpublished draft stores both checkpoints as `nivo-list-dialogue.pt` and `nivo-turns.pt`, the comparison as `nivo-list-scores.json` and the asset digests in `SHA256SUMS`. Only load trusted weights. The report records aggregate counts, loss and hashes without generated replies.

For the additional phrasing check, copy the draft's `unseen.py` to the repository root. Run `python unseen.py "$parent" run/nivo-instructions.pt turns/nivo-instructions.pt`. The check verifies split separation before scoring.
