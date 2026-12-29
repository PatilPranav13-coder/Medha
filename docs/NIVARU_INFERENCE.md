# Nivaru 100-layer deduction and English conversation experiment

This offline Nivo experiment continues the [recovery checkpoint](NIVARU_RECOVERY.md). It fixed the previous four syllogism failures and twelve conditional comparison failures. Its biggest remaining limitation is phrasing. On a small post-training probe it solved eight new questions within the parser's grammar and missed all eight outside that grammar.

## How to read the scores

The model generates each reply greedily, including the end marker. Subsequent turns receive the model's own replies. A complete dialogue passes only if **every** reply exactly matches the reference tokens. A different but reasonable acknowledgment can therefore fail. The original failures guided development. The additional structured checks also informed iteration. They measure narrow transfer to new combinations and wording. The test suite checks that the dialogue practice file excludes all of these exact user utterances after basic normalization.

| Structured checks | Recovery | This run |
| --- | ---: | ---: |
| Original syllogisms | 0/4 | 4/4 |
| Original conditional comparisons | 0/12 | 12/12 |
| Original revised preferences, three turns | 6/16 | 16/16 |
| Shuffled class inclusions, converse and distractors | 0/36 | 36/36 |
| Membership with exclusions and unknowns | 0/36 | 36/36 |
| Mixed comparison directions and disconnected chains | 0/36 | 36/36 |
| Implications, contraposition and invalid converses | 0/24 | 24/24 |
| Informal recall questions, three turns | 8/32 | 32/32 |
| Changed opening, revision and question, three turns | 0/16 | 14/16 |

In the last row both checkpoints got the final value right in 16/16 dialogues. The gain came from the first two replies. The older recovery audit's separate preference set stayed at 12/16 complete and 16/16 final.

### Additional tests after training

The supplemental `fresh.py` probes were written after training. They were kept out of optimization and checkpoint selection.

| Additional checks | Recovery | This run |
| --- | ---: | ---: |
| New examples inside the grammar | 0/8 | 8/8 |
| Broader paraphrases, word problems and day arithmetic | 0/8 | 0/8 |
| Informal preference edits, three turns | 1/8 | 4/8 |
| Three-turn social exchanges with expected cues in every reply | 0/4 | 4/4 |

The social exchange test matched 12/12 cues this time. A separate 20-prompt single-turn screen rose from 0/20 to 17/20. The latter matched 4/4 expressions of gratitude, 4/4 closings, 3/4 expressions of confusion, 3/4 requests for support and 3/4 celebrations. Both screens look for phrases in the output. A phrase can occur in a bad answer. The short-reply model tends to repeat a single response for each of five intents. It can misread a request or fail to respond, especially when an utterance mixes a task with a social cue. The new readout proposed no direct replies on 42 unrelated or unsupported single-turn probes. The base model may still give poor answers on those prompts.

### Retention

* Across 1,050 existing cases, including eight languages, both models passed the same 902 complete cases. There were zero individually lost or gained successes. Instructions stayed at 257/320. Japanese instructions remain weak at 10/40.
* The candidate matched the prior recorded depth audit. The fixed-history regression suite stayed at 2,141/2,281 and the separate wording challenge stayed at 107/220. The generated-history results included 66/66 earlier English dialogues, 66/72 multilingual dialogues, 74/80 engineering equations and 120/120 list programs. The separate 40-program recovery test passed 40/40 by exact match and syntax tree. No generated code was executed.
* Some sets overlap. Keep the denominators separate. The scores measure this research checkpoint with its optional readout enabled. The application continues using its existing model.

## What was trained

The model has 100 Transformer blocks, width 96, an 8,192-token vocabulary and a 192-token context. The new version 5 readout adds 320,710 trainable parameters, bringing the total to 11,861,357. All 927 existing checkpoint tensors and the tokenizer matched the parent exactly. No external corpus, user conversations or paid compute were used.

* **Deduction.** A small neural network learned one step of positive and negative evidence propagation with 320 optimizer updates on 2,048 synthetic five-node graphs. It matched both evidence channels for every node on 256/256 synthetic eight-node validation graphs after eight steps from one source per graph. At inference a bounded English parser builds the graph. The network propagates evidence and a deterministic policy reads out Yes, No or Unknown. Comparisons reuse the trained direction classifier. This arrangement separates learning the inference step from recognizing language.
* **Dialogue.** The intent classifier and recurrent decoder trained for 480 steps on 307 authored examples, including examples that should receive no specialized reply. The decoder uses 68 of the existing token IDs. The model reuses the frozen span scorer for earlier and current values. It sees only user turns in the trusted chat format. Earlier readout versions remain available to old checkpoints.

The parser accepts at most eight short premises and 18 nodes. A universal statement alone establishes no individual existence. A named counterexample can refute a universal. Inconsistent named evidence and contradictory orders yield Unknown. A positive conditional premise can transfer evidence forward. A false consequent can transfer negative evidence backward. A true consequent alone leaves the antecedent undetermined. For example, given “If the valve is open, the lamp is on. The lamp is on. Is the valve open?” the intended answer is Unknown. This grammar handles simple states with a positive antecedent. It cannot reliably parse arbitrary predicates, disjunction, nested conditionals, negated antecedents or general English. Unsupported questions fall back to the previous path or base model. The parser and decision policy account for part of the observed gains.

## Reproduce offline

The unpublished GitHub drafts hold the weights outside Git. Check each download against its own `SHA256SUMS` before loading. Use a fresh output path. With PyTorch 2.15.0+cpu, seed 42 and a single thread, two runs produced byte-identical files. Other systems may differ.

| File | SHA-256 |
| --- | --- |
| `nivaru-recovery.pt` | `3a66f6635bea2653430239d83daf918b0e8340e3b207a76d63e6701097340d36` |
| `nivaru-logic.pt` | `744325cbcc80c8c18965b8fa121bc9361c8d701bfbae11003b121c639104a2f2` |

Run from the repository root. Set `D` to the directory containing the supplemental files from the new draft. The draft also contains `nivaru-inference-scores.json` with the scores and training metadata.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD"
python -m medha_local_llm.train_inference nivaru-recovery.pt --out reproduced.pt
python -m unittest medha_local_llm.tests.test_inference
python -m scripts.audit_inference nivaru-recovery.pt reproduced.pt
python -m scripts.audit_informal nivaru-recovery.pt reproduced.pt
python -m scripts.audit_recovery nivaru-recovery.pt reproduced.pt
python -m scripts.audit_depth reproduced.pt
python "$D/transfer_check.py" nivaru-recovery.pt reproduced.pt
python "$D/retention.py" nivaru-recovery.pt reproduced.pt
python "$D/fresh.py" nivaru-recovery.pt reproduced.pt
python "$D/adverse.py" reproduced.pt
```
