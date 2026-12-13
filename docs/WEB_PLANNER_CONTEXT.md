# Contextual web planner

Medha's web planner extracts ten kinds of requirements from short English
briefs. This experiment continues the [v1 planner](WEB_PLANNER.md) using CPU
PyTorch. It runs offline and can propose an App Factory plan for review.
It does not change chat, generate a finished application, run tools or
advance the WP3 release gate. The trillion-parameter research model is
separate.

## What changed

The 147,875-parameter network copies both trained Transformer blocks, the
final normalization and the shared words from v1. It initializes a separate
11-class output layer from the pilot's tag vectors. A learned character
network averages hashed three-character sequences and passes them through
two linear layers with a SiLU activation. The resulting vector augments
each word embedding.

The third Transformer block can look ahead. For example, the planner needs
to see the end of a sentence to distinguish “search is required” from
“search is not required.” Its attention mask excludes right padding. This
mode rejects key/value caches. The regular language model stays causal.

At prediction time, an unfamiliar word can contribute only if it is 4–24
characters long and one training word shares at least two thirds of its
distinct character trigrams. Only shared trigrams contribute. Test the
spelling before hashing because bucket collisions caused false predictions
in development. Continue to require a tag score of at least 0.8. This
score is uncalibrated.

## Training and controls

The corpus has 24,283 distinct synthetic briefs, including the 5,488 v1
requests. It adds exclusions before and after a feature, incidental mentions,
and neutral descriptions. No private messages or external completions are
used. The nine reserved positive pairs stay out of training. The evaluator
rejects normalized duplicates across panels or between training and evaluation.

Each continuation updates all three blocks for 2,400 AdamW steps with 32
briefs per batch. The learning rate decays from 0.0015 to 0.00015 using a
cosine schedule. The data seed is 902 and the training seed is 2911. During
training we drop 15% of lexical embeddings and simulate unknown spellings
on 10% of eligible background tokens.

The causal control has the same parameters, starting weights, batch order,
optimizer and spelling policy. Only the last block's attention direction
changes. The original v1 model provides a second baseline. Its data and
architecture differ, so improvements over v1 cannot be attributed solely
to the attention change.

## Original measurements on 13 December 2026 before the masking fix

Each brief requires an exact match of the full feature set. A contrast pair
counts only if both requests are correct. The 30 pairs use three repeated
sentence frames, so they measure a narrow distinction. The first four
panels informed development. We added the 30 confirmation requests after
fixing the final recipe and spelling policy. All cases are authored examples.
They do not measure performance on production traffic or general coding.

| Panel | Parent A | Causal A | Context A | Parent B | Causal B | Context B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reserved combinations | 104/104 | 0/104 | 104/104 | 104/104 | 84/104 | 99/104 |
| Original transfer | 15/30 | 22/30 | 24/30 | 15/30 | 20/30 | 19/30 |
| Additional diagnostics | 12/40 | 19/40 | 23/40 | 12/40 | 18/40 | 21/40 |
| Opposite requirements, both correct | 0/30 | 0/30 | 20/30 | 0/30 | 0/30 | 24/30 |
| Confirmation | 12/30 | 16/30 | 22/30 | 9/30 | 16/30 | 16/30 |

Both local runs used v1 weights from GitHub Actions. Each row below identifies
the exact checkpoint by SHA-256. Rebuilding from scratch can change results.

| Run | Parent | Context |
| --- | --- | --- |
| [A](https://github.com/PatilPranav13-coder/Medha/actions/runs/49064231040) | `2530b106362c1a5e1ce0c98aa61e9722f1261f1deebde05bf1875d0c62b0626b` | `ef615fb04e0c42a577433ba75eae1d83f11c5470181b77a2abdd051c2b6cfe6e` |
| [B](https://github.com/PatilPranav13-coder/Medha/actions/runs/49063694382) | `571a7319a182243007c80db4c2ddf4a036e74bae378b47ab3d224bf963061cec` | `daf17e8d3f37a87c068c1b62289334ef9de6149d44e588e2e89f167d31f4a2f1` |

Context A made three extra predictions and missed six features on confirmation.
Both runs struggled with implicit requests to retain data and with an API
mentioned only to exclude it. Context B missed five development cases and
tied its causal control on confirmation. Both passed the tourism and task
management proposals up to owner approval. Further work needs more varied
independent briefs and repeat runs before any deployment decision.

## Rechecking augmentation on 13 December 2026

In the original training recipe, any word with the background label was
eligible for replacement except eight protected terms. Replacing one word
at a time exposed 420 conflicting training comparisons, including the
difference between keeping a feature and skipping it. This counts possible
collisions in the corpus, not the number sampled in a particular run.

The `preserve-cues-v1` policy protects feature phrases and exclusion cues.
Even replacing every eligible token leaves zero conflicting labels in the
corpus. The training records now include the masking policy. We repeated
both 2,400-step continuations per parent on CPU. All 14 proposal and approval
tests passed for each contextual checkpoint. The following panels have now
been seen during development.

| Panel | Causal A | Context A | Causal B | Context B |
| --- | ---: | ---: | ---: | ---: |
| Reserved combinations | 49/104 | 104/104 | 94/104 | 103/104 |
| Original transfer | 25/30 | 26/30 | 23/30 | 26/30 |
| Additional diagnostics | 18/40 | 18/40 | 24/40 | 23/40 |
| Opposite requirements, both correct | 0/30 | 20/30 | 0/30 | 20/30 |
| Confirmation | 15/30 | 18/30 | 13/30 | 15/30 |

Transfer improved for both starting checkpoints. Confirmation fell from
22 to 18 for A and 16 to 15 for B. These results support fixing contradictory
labels, but they do not justify deploying either model. The two approval
tests still stop before any specialists generate code.

## Reproduce

Use the existing CPU workflow dependencies. Start from the verified v1
artifact extracted into `reports/web-planner`. Set `PLANNER_SHA256` to
the parent digest printed by its trusted training run. Use new output
directories for every run.

```bash
parent=(--base reports/web-planner/web-requirements.pt --sha256 "$PLANNER_SHA256")
python -m medha_local_llm.train_web_context "${parent[@]}" --causal-control --out reports/web-control
python -m medha_local_llm.train_web_context "${parent[@]}" --out reports/web-context
python -m medha_local_llm.evaluate_web_context "${parent[@]}" \
  --candidate reports/web-context --control reports/web-control
python -m unittest medha_local_llm.tests.test_web_context
MEDHA_WEB_PLANNER_DIR=reports/web-context python -m pytest \
  backend/tests/native_web_acceptance.py backend/tests/test_factory_web_proposal.py -q
```

The [workflow](../.github/workflows/web-planner.yml) publishes
`medha-web-context-cpu`. Extract it under `reports/` to get `web-context/`
and `web-control/`. Both contain weights and a training record. The context
directory also contains the comparison and approval records. Verify the
chosen checkpoint against its training log. The workflow trains the control
first. To preview the contextual model, set `CONTEXT_SHA256` to the second
continuation digest.

```bash
printf '%s\n' 'Build a searchable directory. A dashboard is not required.' |
  PYTHONPATH=backend:. python -m app.factory.web_proposal \
    --checkpoint reports/web-context/web-requirements.pt --sha256 "$CONTEXT_SHA256"
```
