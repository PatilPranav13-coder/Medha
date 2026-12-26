# Nivo v2 supervised chat pilot

This CPU experiment uses a native 366,240-parameter Transformer with three layers, 96-dimensional embeddings, four query heads, two KV heads, a 192-token context and 640 vocabulary entries. It is an experimental checkpoint for narrow tasks. Leave the production model unchanged.

## Reproduce

Use revision `de19746` to retrain with the historical v2 split. New runs use [Unicode word boundaries](NIVO_TOKENIZER.md). Replaying a stored checkpoint retains its own split.

Run from the repository root in the existing PyTorch environment. Use a new output directory per run. The example commands use a single CPU thread and seed 42. Each stage takes 1,600 optimizer steps with 16 examples per batch. The two continuation runs start from the same saved v2 weights, tokenizer and training rows. They reset AdamW and the cosine learning rate schedule. There is no optimizer-state resume.

```bash
python -m medha_local_llm.nivo_pilot --out reports/v1 --tokenizer-version 1
python -m medha_local_llm.nivo_pilot --out reports/v2 --tokenizer-version 2
python -m medha_local_llm.nivo_pilot --out reports/plain --warm-start reports/v2/nivo-v2.pt
python -m medha_local_llm.nivo_pilot --out reports/aligned --warm-start reports/v2/nivo-v2.pt --numeric-copy-weight 0.25
```

Use `--replay` to generate each reply from its prompt alone. Include `--transfer` for the separate wording check.

```bash
python -m medha_local_llm.nivo_pilot --replay reports/aligned/nivo-v2.pt
python -m medha_local_llm.nivo_pilot --replay reports/aligned/nivo-v2.pt --transfer
```

## Data and evaluation

All 921 examples come from the nine starter chats, original coding fixtures and deterministic equation and sensor templates. Only the training split contributes to the vocabulary and optimizer. The two tokenizer versions use the same conversations and seed. Full training JSONL SHA-256 is `b7fa616b2ba6f4590f133c847785f9b662c5adc850b08ec3bc075579cbdd7d52`.

- Starter tests change the question but reuse a known answer.
- Python holds out operation and constant pairs. Equation prompts ask for direct substitution into one of four equations without evaluating it.
- The sensor prompts test retrieval of one of two readings in a short conversation. Both language variants and all equation templates reserve the same ordered number pairs.
- The first 225 held-out prompts informed further training decisions. Treat them as development examples. The separate 142-prompt transfer check uses new wording with the same reserved combinations. It measures sensitivity to wording within the same tasks. It cannot measure broad chat, coding or engineering ability.

The report scores the top prediction at every final-answer position under causal attention. A reply passes only when every ID and the final EOS match. Replay separately uses greedy generation with the KV cache. This strict score rejects equivalent code, alternative explanations and formatting changes. Target-token loss is useful within one tokenizer, but the units differ between v1 and v2.

Numeric alignment is off by default. An optional auxiliary loss rewards attention from one final-layer head to matching decimal tokens in earlier user content. Authored answers, future text and tool results cannot act as sources. This training signal is meant for transcription tasks where numbers should be copied. A repeated number may have several matching sources. No calculation or external lookup is performed at inference time.

## Measurements

| Prompt group | Rows | v1 | v2 | v2 continued | v2 continued with alignment |
| --- | ---: | ---: | ---: | ---: | ---: |
| Starter rephrasing | 9 | 1 | 1 | 1 | 1 |
| Python | 6 | 0 | 1 | 6 | 6 |
| Python rephrasing | 6 | 0 | 0 | 0 | 2 |
| Equation setup | 68 | 1 | 21 | 68 | 68 |
| Equation rephrasing | 68 | 0 | 0 | 0 | 0 |
| English readings | 34 | 4 | 9 | 34 | 34 |
| Hindi readings | 34 | 4 | 8 | 34 | 34 |
| Total | 225 | 10 | 40 | 143 | 145 |

The aligned continuation scored 145/225 and was selected before running the additional wording probes. The selected checkpoint saw 3,200 optimizer steps across the two stages. Counts are exact generated replies. Both randomly initialized models matched zero complete replies. Alignment improved only two Python rephrasings in this comparison. Its development loss was worse than ordinary continuation (0.857 versus 0.794 nats per final-answer token). This single seed provides weak evidence for an alignment benefit.

On the separate wording check, the selected checkpoint matched 57/142 replies.

| Additional wording | Exact replies |
| --- | ---: |
| Python | 0/6 |
| Equation setup | 23/68 |
| English readings | 34/34 |
| Hindi readings | 0/34 |

The model depends heavily on the phrasing used during training. Test future changes against new tasks and more varied questions. Do not use these scores as evidence of general multilingual proficiency or accurate engineering advice.

The training split encoded to 39,674 IDs with v1 and 38,938 with v2. On the pilot CPU, encoding the v2 chats one at a time at commit dee4f30 took a median of 112.86 ms across nine passes. The new shared training iterator returned identical IDs plus masks in 35.93 ms. The timing covers this repetitive dataset only.

The selected checkpoint has SHA-256 `b000458c9b50654c6498803901c43af0ebf64a2a6a37cd2ccdbbb79e7b6ccb7c`. The training run used PyTorch 2.15.0+cpu. Checkpoint file hashes can vary with serialization and environment.

## Use with a trusted corpus

The starter trainer accepts one complete `User:` and `Nivo:` pair at a time, with historical `Medha:` replies still supported. For multiline content, pass `--format jsonl` and provide one object per line containing only a `messages` list. Messages contain `role` and `content`. Only use examples you have reviewed and have permission to train on. Do not use production chats, raw tools or dataset records that still require split or licence checks.

```json
{"messages":[{"role":"user","content":"What is your name?"},{"role":"assistant","content":"My name is Nivo."}]}
```

```bash
python -m medha_local_llm.train --format jsonl --corpus authored.jsonl --checkpoint reports/new.pt --tokenizer-version 2
```

The trainer keeps the corpus and padded tensors in memory. Overlong examples are rejected. With `--warm-start`, the source model supplies all dimensions and token IDs. Specify its matching tokenizer version. Always write to a different path. Numeric alignment is limited to 512 positions because it materializes a square attention matrix. The development app accepts `MEDHA_EXPERIMENTAL_CHECKPOINT` pointing to the selected checkpoint. It uses sampling by default, so responses may differ from greedy replay.
