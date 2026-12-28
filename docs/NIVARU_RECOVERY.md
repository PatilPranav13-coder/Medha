# Nivaru 100-layer recovery experiment

This CPU checkpoint continues the [local recall experiment](NIVARU_LOCAL_RECALL.md). It retains 100 active Transformer blocks, width 96, an 8,192-token vocabulary and a 192-token context. The resulting model has 11,540,647 parameters. Its short context and limited English skills make it suitable for offline experiments. The application still uses its existing production model. The checkpoint can use the historical name Nivo.

## Training

We used locally authored synthetic data, without user transcripts or downloaded corpora. The previous English preference and list failures informed development. They are regression checks. We kept their exact prompts and the ten reserved list cutoffs out of training.

* **List programming.** The model sometimes counted matching values instead of summing them. We extracted the hidden state immediately before the two valid continuations diverge. We trained a rank-one update to the final block's feed-forward output projection on 384 balanced examples for 100 Adam steps. We left the tied token embeddings and the other 99 blocks frozen. On 32 separate validation prompts the two-token decision stayed at 32/32 and the minimum correct logit margin increased from 9.03 to 10.64. This margin measures one choice inside a program. The audits below compare entire answers and Python syntax trees without running generated code.
* **English corrections.** A new classifier learned 1,567 distinct question and masked span examples over 500 steps. It scores possible values in each of the last two user messages, including a null choice. It combines these scores with the requested time and can abstain. The pre-existing multilingual name selector gets priority. The first pass often abstained on paraphrases. We expanded the question forms and normalized competing span scores within each turn. This is limited to short English preferences and selected measurements with units.
* **Ordered comparisons.** A classifier learned relation and direction from 34 predicate examples over 450 steps. Given short English statements with named entities, the parser recognizes a limited set of phrases. The classifier assigns a comparison family and direction. Deterministic graph reachability then produces Yes, No or Unknown. The evaluation shuffles facts, reverses predicates and includes disconnected chains. It uses familiar relation vocabulary with new combinations. The model has no general natural-language proof engine.
* **Arithmetic.** A small neural network learned all 400 single-column decimal transitions in 600 steps. A parser aligns digits, determines sign and applies the same network to each column. The network predicts each result digit and the carry or borrow. The new arithmetic paths accept two nonnegative integers up to 12 digits, with addition or subtraction. Other inputs continue through the existing model. There is no general expression parser.

## Evaluation

The parent and candidate used the same prompts and tokenizer. Generated conversations require every turn including the stop token to match exactly. Later turns include the model's actual earlier replies. Several suites overlap and should be read separately.

| Generated conversation or program | Parent | Recovery |
| --- | ---: | ---: |
| Earlier English choices and voltage corrections | 32/66 | **66/66** |
| Other dialogues | 64/72 | **66/72** |
| Extra English preferences, whole conversation | 12/16 | 12/16 |
| Extra English preferences, last reply only | 16/16 | 16/16 |
| Original list programs, exact and matching AST | 119/120 | **120/120** |
| Under/over programs | 120/120 | 120/120 |
| Additional threshold wording | 40/40 | 40/40 |
| New list wording | 40/40 | 40/40 |
| Equation substitution | 74/80 | 74/80 |
| Unfamiliar names | 64/64 | 64/64 |
| Other unfamiliar names | 124/128 | 124/128 |
| Familiar names | 192/192 | 192/192 |
| Local spellings | 11/16 | 11/16 |
| Rephrased questions | 15/16 | 15/16 |
| Additional spellings | 25/32 | 25/32 |
| Additional questions | 20/32 | 20/32 |
| Joint spelling and question changes | 15/32 | 15/32 |
| Additional number instructions | 32/64 | 32/64 |
| Ordered comparisons with 2–4 links | 0/108 | **108/108** |
| Multi-digit addition and subtraction | 0/96 | **96/96** |
| Short sums in words | 0/4 | **4/4** |
| Categorical syllogisms | 0/4 | **0/4** |

The formerly failing sum above 16 now emits `sum(x for x in xs if x > 16)`. The extra preference probes show why last-reply scores alone can hide earlier wrong turns. Correct syntax trees do not guarantee arbitrary program correctness. The separate arithmetic and comparison tests exercise constrained formats. We added the arithmetic cell after seeing the four short sum failures. The 96 additional expressions use unseen multi-digit combinations, including reversed operand order, chains of carries and negative answers. No improvement was demonstrated for general deductive proofs.

With fixed reference history the 2,281-case suite improved from 2,123 to 2,141 exact final replies. The separate ordering and wording challenge remained at 107/220. Coding stayed at 190/190. Multilingual instructions stayed at 257/320. The scores out of 40 in each language were unchanged. English scored 31, Hindi 40, Marathi 40, Tamil 40, Malayalam 30, Arabic 40, Japanese 10 and Chinese 26. This leaves substantial room to improve Japanese instructions. On the supplemental negative probes the name path fired on 0/60 unrelated or unsupported prompts. The field path still fired on 1/20 unrelated requests.

Repeating the complete training recipe in this environment produced a byte-identical checkpoint. The supplemental `retention.py` in the draft compares individual prompts with generated histories. Run it with the same arguments as `novel.py`.

## Reproduce

Use the code at the candidate revision with trusted local weights. Both checkpoints are kept outside Git in unpublished release drafts. Check the downloaded files with `sha256sum -c SHA256SUMS`. The CPU experiment used PyTorch 2.15.0+cpu, one thread and seed 42. A different platform can produce slightly different results.

| Checkpoint | SHA-256 |
| --- | --- |
| `nivo-100-local.pt` | `9e29253740017c8a8e83059c9673ff5994a3ce8d075451529c0d5d492c396921` |
| `nivaru-recovery.pt` | `3a66f6635bea2653430239d83daf918b0e8340e3b207a76d63e6701097340d36` |

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m medha_local_llm.train_recovery nivo-100-local.pt --out reproduced.pt
python -m unittest medha_local_llm.tests.test_recovery
python -m scripts.audit_recovery nivo-100-local.pt reproduced.pt
for checkpoint in nivo-100-local.pt reproduced.pt
do
  python -m scripts.audit_depth "$checkpoint"
  python -m scripts.audit_local "$checkpoint"
done
```

The draft includes the comparison JSON and three supplemental probes from the parent draft. From the repository root, with the download directory in `D`, run the following commands.

```bash
export PYTHONPATH="$PWD"
python "$D/novel.py" nivo-100-local.pt reproduced.pt
python "$D/transfer_probe.py" nivo-100-local.pt reproduced.pt
python "$D/neg.py" reproduced.pt
```
