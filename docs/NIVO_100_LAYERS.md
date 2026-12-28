# Nivo with 100 hidden Transformer layers

The experimental CPU checkpoint `nivo-100-blocks.pt` contains 100 independently parameterized decoder blocks, each with grouped-query self-attention and a feed-forward network. Its width is 96. It has 10,943,328 decoder parameters and a 66,547-parameter learned copy component, for **11,009,875 parameters** total. It uses the existing 8,192-token v3 vocabulary. Production configuration and the 1B and 1T designs are unchanged.

## Training

Start from [the previous dialogue experiment](NIVO_TRANSFER_RESULTS.md) and its `nivo-turns.pt` weights. All new data comes from locally authored synthetic examples. No user logs, external datasets or model APIs were used. Keep the four original unfamiliar names and eight additional spellings out of these training recipes. The original 40 comparison questions and 64 name conversations have fixed digests. Their earlier failures guided development, so treat them as regression tests.

| Stage | Updated weights | AdamW steps | Batch | Initial rate |
| --- | --- | ---: | ---: | ---: |
| Continuation | Three existing blocks and the rest of the original model | 1,200 | 16 | 0.00036 |
| Expansion | 97 new blocks | 48 | 8 | 0.00002 |
| Focused practice | Final two blocks | 128 | 16 | 0.00024 |
| Word selection | Copy component only | 480 | 64 | 0.02 |

1. Rehearse 17,058 distinct examples with localized dialogue, list problems, coding and equation substitutions. Validation loss on 1,026 examples rose from 0.11046 to 0.11665. The best intermediate measurement was 0.09997 at step 300. We used the end of the fixed schedule.
2. Insert 97 blocks before the final trained block. Give each block distinct weights. Zero only the attention and feed-forward output projections to reproduce the parent logits exactly on a probe before updating the new blocks. Optimize 9,852,096 parameters on batches from the same training split. Validation loss on every 16th validation row (65 examples) rose from 0.09845 to 0.11409.
3. Cache the causal outputs of the frozen first 98 blocks with dropout disabled. Tune the final two on 870 examples targeting comparison order and conversation openings. Loss on the same 65-row probe fell to 0.06173. This small probe cannot substitute for the full validation set.
4. Train a separate distribution on 10,106 synthetic examples, including 3,098 abstention targets. Character n-grams represent the question. A small neural scorer uses spelling, word position and turn order to select a word from the two preceding user messages or abstain. With a posterior of at least 0.97 on a word, mix its token sequence and end marker into the decoder distribution while the generated prefix agrees. The pointer runs at inference. Training loss measures the base decoder only.

## Greedy generation

Use the model's actual previous replies and require every turn, including the end marker, to match. The four columns separate the parent, the three-block continuation, expansion before focused tuning, and the finished model with the copy component. The combined effect of the last two stages cannot be attributed to depth. Compare program syntax trees without executing generated code. Equation cases test substitution and operand order.

| All turns correct | Cases | Parent | Continued 3 | Expanded 100 | Final 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original under and over | 40 | 20 | 20 | 20 | 40 |
| Two additional comparison templates | 80 | 20 | 80 | 79 | 80 |
| Earlier list programs | 120 | 100 | 120 | 120 | 120 |
| Equation substitutions | 80 | 70 | 75 | 74 | 74 |
| Four unfamiliar names | 64 | 0 | 0 | 0 | 64 |
| Eight additional names | 128 | 0 | 0 | 0 | 124 |
| Familiar name changes | 192 | 67 | 72 | 66 | 192 |
| Short lessons | 16 | 15 | 15 | 15 | 15 |
| Earlier English conversations | 66 | 29 | 5 | 6 | 40 |
| Other dialogues | 72 | 35 | 19 | 19 | 40 |

Each of eight languages passed 8/8 original unfamiliar-name dialogues and 24/24 familiar-name dialogues. On the additional names Tamil and Arabic passed 14/16 each. English, Hindi, Marathi, Malayalam, Japanese and Chinese passed 16/16 each. All 128 final answers were correct, including four conversations with an earlier error. All 120 under and over programs also matched the expected syntax tree.

With supplied reference histories, the final model matched 1,959/2,281 final replies including the end marker, up from 1,946. Across a separate set of 220 order and wording cases it scored 108, up from 93. These are overlapping diagnostics with different scoring rules. Do not add them to generated-conversation totals. New instruction accuracy fell from 125/320 to 120/320 and cases presenting the new value first fell from 17/80 to 11/80.

## Limits observed after training

Additional probes written after freezing this checkpoint tested wording and writing systems separately. Each conversation used the same two names across questions within its category. The questions and scripts are available in the draft. These tiny tests illustrate failure modes.

| New probe | Parent | Final |
| --- | ---: | ---: |
| Different name questions in eight languages | 0/16 | 5/16 |
| Accented or local-script names with familiar question forms | 0/16 | 1/16 |
| Cutoff before the list instruction | 19/40 | 40/40 |

The copy component is biased toward single, capitalized Latin words. It can miss word boundaries in scripts written without spaces. Treat the name results as narrow improvements. A development test for inappropriate copying triggered once in 60 cases (one of the 16 requests lacking a prior name). An earlier, more permissive prototype triggered eight times, though it scored 50/66 on English conversations. We chose fewer unwanted copies. The prototype also used different negative training examples, so this comparison does not isolate the confidence threshold.

## Depth and CPU cost

All 100 blocks changed the hidden state on a validation probe. On a 38-token English prompt, bypassing each block individually changed the next-token logits in all 100 cases. The smallest maximum absolute change was 0.00549 and the largest was 10.743. A measurable change does not establish that every block improves accuracy.

Single-thread CPU wall time for 16 greedy tokens, including the prompt, was 55.7 ms for the parent and 1,034 ms for the final checkpoint (median of five runs after warm-up, fixed length, same shared machine). The prompt KV cache grew from 43,776 to 1,459,200 bytes. These numbers describe this machine and this prompt.

## Reproduce

Use a fresh directory for each output and an existing trusted copy of the parent. The run used PyTorch 2.15.0+cpu, seed 42 and one CPU thread per training process. Serialization and numerical results may vary with the environment.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m medha_local_llm.nivo_instructions nivo-turns.pt --out continued --recall --steps 1200 --learning-rate 0.00036
python -m medha_local_llm.deepen continued/nivo-instructions.pt --out deep
python -m medha_local_llm.depth_tune deep/nivo-deep.pt --validation continued/validation.jsonl --out tune
python -m medha_local_llm.train_pointer tune/nivo-tuned.pt --out nivo-100-blocks.pt
python -m unittest medha_local_llm.tests.test_depth
python -m scripts.audit_depth nivo-turns.pt
python -m scripts.audit_depth nivo-100-blocks.pt
```

The unpublished GitHub draft includes the final weights, `nivo-100-scores.json`, `SHA256SUMS` and three auxiliary scripts. To check the downloaded files, use `sha256sum -c SHA256SUMS` in their directory. With the project importable, run `python bench.py nivo-turns.pt nivo-100-blocks.pt`, `python novel.py nivo-turns.pt nivo-100-blocks.pt` and `python neg.py nivo-100-blocks.pt`. The first two compare models. The third probes word selection in contexts where copying is unwarranted.

| Checkpoint | SHA-256 |
| --- | --- |
| Parent | `938e2c3ca67491bd9b44086023f8fd3d156c705a472db101f0c176fb945fc7df` |
| Final | `0559f5867176a9268f256979888572d551407228356d3c95f8a1a9e8bf163d40` |

Load the checkpoint with `medha_local_llm.model.load_checkpoint` from this revision. Use `vocab.encode_chat(history, add_assistant_prompt=True)` with a trusted role structure and `model.generate` for multi-turn inference. Single-message clients must supply the previous turns to use recall. Direct cached forward calls on pointer checkpoints require the matching `prior_tokens`. Old checkpoints continue to use the ordinary decoder.
