# Six-block continuation and skill retention

This experiment continues the [650-step Transformer](NIVARU_CORE.md) and uses the earlier English checkpoint as the reference for skills it lost. Both use tokenizer v3, a 192-token context and a depth of 100. The experiment leaves application defaults unchanged.

## What changed

Both checkpoints must have identical embeddings, blocks 1–94, output normalization, vocabulary head and optional v6 readout. Loading a mismatched pair stops the run. Cache the frozen 94-block prefix separately for each training conversation. Update all 54 parameter tensors in blocks 95–100, including attention projections, feed-forward projections and both normalizations. That trains 609,408 Transformer parameters, three times the previous 203,136.

A second copy of the last six blocks keeps the reference weights frozen. A 98,378-parameter classifier chooses the branch using the current user turn. Its first 350 steps learn word and phrase features. A further 180 steps use repeated-word positions and sentence shape for multi-sentence requests and additional legacy examples. Each reply uses the same decision throughout generation. Only requests with a score of at least 0.985 for the new branch take it. Absent or invalid chat framing defaults to the reference. The router predicts no answer tokens.

Both paths execute so the decoder can keep independent attention histories. This increases parameter count from 12,318,075 to 13,025,861 and KV storage from 100 to 106 layers at a given length. Each prediction still has a depth of 100. The added routing and memory overhead matters for inference. A single decision can still send an unfamiliar request to the wrong branch.

## Data and selection

All examples come from project generators or new authored templates. No external corpus or private conversation was used.

- Start with 384 balanced evidence questions and 121 conversational examples from the previous run. Add 1,804 examples about past conditions, ordering, inclusion, implications, abilities, prerequisites, events, calendars and equal groups.
- Rehearse 736 older examples covering name recall, tutoring, instructions, Python, engineering equations, preferences, corrections and topic changes. The language groups include English, Hindi, Marathi, Tamil, Malayalam, Arabic, Japanese and Chinese. Another 1,398 examples teach the router about earlier tasks. For the final routing pass, generate 4,608 additional training variants by adding unrelated sentences and changing question phrasing. They supply only routing labels.
- Each step samples six evidence rows, five social rows and ten rows from one other uniformly selected family. The assistant-token losses have weights 0.28, 0.30 and 0.42. Six additional rehearsal rows contribute 0.85 times KL divergence from the frozen reference and 0.15 times supervised cross-entropy. This anchors the updated branch before the fallback is applied.
- Use AdamW with initial rate 0.00027, cosine decay to 0.000027 and gradient clipping at 1. Use seed 914 for the initial router and Transformer, then 915 for the structural routing pass. Score every 50 steps. The lowest validation loss across 350 updates occurred at step 300. On 339 validation examples, loss went from 2.6614 to 1.3745 and correct next tokens from 966 to 1,147 of 1,435. Step 350 reached 1.3813. These scores condition on the correct answer prefix.
- The router chose the updated branch on 336 of 339 focus validation requests and one of 1,320 older validation turns. Raising the cutoff to 0.9999 removed that false positive and also missed eight of 24 evidence questions. The initial lexical router had failed to transfer to unfamiliar names. Treat the reused test sets as development measurements. The 72 polarity probes informed a second structural routing experiment. We froze the resulting weights before writing a separate 72-question holdout.

The overlap audit found no identical normalized full prompts between any of the four data pools above (including validation) and 3,797 distinct prompts in the earlier and extended evaluation suites. Related templates, vocabulary and individual dialogue turns can still recur. No conclusion about unrestricted conversation, general reasoning or larger models follows from these results.

## What changed in the Transformer

These scores disable both the v6 answer readout and the frozen path. A complete greedy answer must match the expected tokens through the end marker. Repeating the same question with different facts helps expose a preference for one answer.

| Exact completions | Incoming | Six blocks |
| --- | ---: | ---: |
| Evidence | 15/24 | 17/24 |
| Short social replies | 3/35 | 5/35 |
| Earlier structured variations | 9/63 | 30/63 |
| Past conditions | 14/24 | 18/24 |
| Race order | 6/48 | 19/48 |
| Category inclusion | 2/12 | 6/12 |
| Implication | 13/36 | 30/36 |
| Abilities | 4/36 | 16/36 |
| Prerequisites | 7/24 | 18/24 |
| Events | 11/24 | 19/24 |
| Calendar | 0/28 | 5/28 |
| Equal groups | 0/48 | 0/48 |
| Last nine families combined | 57/280 | 131/280 |

The raw Transformer kept every previous success in evidence and short social replies. On structured variations it gained 23 and lost two. On the nine additional families it gained 87 and lost 13. It still cannot reliably distinguish lack of evidence from a negative fact. Exact social matching is strict, and the score is insufficient evidence of general dialogue ability.

## Testing the selector

The first structural router sent rephrased evidence questions to the earlier model. The integrated score on 72 probes fell from 35 to 23, although the updated Transformer scored 43. We added the training-only variants described above and repeated the structural fitting from the same first-stage classifier. Only the three classifier tensors changed. An independent refit produced identical router weights. This brought the integrated result to 43/72. These probes are now development data.

The separate holdout then tested new names and traits, new wording and unrelated context. The incoming model got 11, 14 and 9 of 24 in those groups. The final model got 17, 16 and 16, respectively. This is **34/72 to 49/72** with and without the readout and router. Only 3/24 sets of three related questions were all correct, up from 0/24. The difficulty is still the change of answer when a single fact changes.

## Retention and use of the integrated model

The retention audit generates all turns separately for each checkpoint. A lost item is a whole conversation the earlier English checkpoint got right and the candidate did not. The fixed-history suite scores just the final response given the expected prefix. It excludes the three additional changed-wording categories. The suites overlap and should not be added together.

| Generated retention | Whole examples correct | Earlier successes lost | New successes |
| --- | ---: | ---: | ---: |
| English reference | 902/1,050 | — | — |
| Incoming 650-step model | 863/1,050 | 42 | 3 |
| Six updated blocks and v6 readout without fallback | 868/1,050 | 38 | 4 |
| Final model including routing | 902/1,050 | 0 | 0 |

This protects observed performance through the reference path. The unassisted weights still forget some earlier skills. The comparison with routing disabled was run before the final classifier fit. Its inputs, readout and all non-router weights were checked to be identical. The extra successes from the incoming model are absent when the reference path handles those requests.

The earlier model with the readout got 2,094/2,281 fixed-history answers correct. The new checkpoint scored 2,141/2,281, level with the English reference. In generated conversations, it got 192/192 familiar names, 124/128 new spellings, 64/64 unfamiliar names, 15/16 tutoring examples, 66/66 older English dialogues and 66/72 correction and preference conversations. The two list suites each scored 120/120. Equation setup recovered from 73 to 74 of 80.

Routing alone reached 17/63 on structured variations and 0/8 on the earlier failures, with the readout disabled. With the v6 readout, both the incoming and new checkpoints got 8/8 earlier reasoning failures and 63/63 structured variations correct. On looser wording the score rose from 1/8 to 3/8. The final model got 15/15 varied repeated-intent turns with no duplicate replies. On the separate informal mixed chats it matched 9/15 expected phrases, down from 10/15. Only one of those five chats matched on every turn. These checks do not establish broad conversational fluency.

**Decision.** Keep this checkpoint experimental. In particular, prioritize missing evidence, equal-group arithmetic, robust informal dialogue and broad multilingual instruction following in future work. Do not use a high assisted score as a substitute for raw generation results.

## Reproduce on CPU

Use Python 3.12 and the project CPU PyTorch 2.15.0 build. Download `nivaru-core2.pt` and `nivaru-english.pt` from the [previous research draft](https://github.com/PatilPranav13-coder/Medha/releases/tag/untagged-a13bdd9e8380596bfb0a). Verify against that draft's checksums. Set `P` to its local directory. Use a fresh output path outside Git, set here to `C`. Set `D` to the directory containing the new supplemental audit files. Drafts require repository collaborator access.

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest medha_local_llm.tests.test_retained
python -m medha_local_llm.train_retained "$P/nivaru-core2.pt" "$P/nivaru-english.pt" --out "$C"
python -m scripts.audit_retained "$P/nivaru-core2.pt" "$C"
python -m scripts.audit_retention_transfer "$P/nivaru-core2.pt" "$C"
python "$D/holdout.py" "$P/nivaru-core2.pt" "$C"
python "$D/val.py" "$P/nivaru-core2.pt"
python -m scripts.audit_depth "$C"
python -m scripts.audit_reasoning "$C"
python "$D/retention.py" "$P/nivaru-english.pt" "$C"
python "$D/no_route.py" "$P/nivaru-english.pt" "$C"
for script in fresh unseen original novel repeated
do
  python "$D/$script.py" "$C"
done
```

The checkpoint loader uses PyTorch's weights-only mode. The training command refuses to replace existing files, checks input digests, verifies the changed tensors and compares all saved weights with a fresh load. Older checkpoints have no retained path. Use this branch's code to load the new file.

| File | SHA-256 |
| --- | --- |
| `nivaru-english.pt` | `22164c98eb706592c14f06b86f1fb711a7d0f28d837996cdf8ce67ad020535e5` |
| `nivaru-core2.pt` | `6bdcb13d360dc9307be2c8f75e2ad4c9305ab3217b655bd6e4f3316794b3a197` |
| `nivaru-retained.pt` | `f5db1b65ba5af228db83b426e98868ac1e080b347751ed3ee657fbdf37777e92` |
