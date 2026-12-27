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

## Combined native draft on Windows

The first table above records the earlier v2 experiment. On this review machine, the unmodified trainer at `de19746` and the integrated trainer both went from 0/225 to **9/225** in 1,600 steps. The 921-example training digest, evaluation digest, serialized vocabulary and every model tensor matched between those two local runs. That rules out a difference in weights from this merge in that comparison. The reason for the different result from the earlier 40/225 run is unknown.

Using the integrated v2 checkpoint as the starting point, another 1,600 steps with numeric alignment at 0.25 produced the following exact matches. The development results use teacher-forced prefix checks with EOS. The separate wording results use greedy KV-cache decoding from the prompt alone.

| Task | Development | Reworded development | Separate wording |
| --- | ---: | ---: | ---: |
| Starter replies | — | 1/9 | — |
| Python | 6/6 | 0/6 | 0/6 |
| Equation substitution | 68/68 | 0/68 | 0/68 |
| English recall | 34/34 | — | 34/34 |
| Hindi recall | 34/34 | — | 0/34 |

That is **143/225** overall on development and **34/142** on separate wording. The first 1,600-step continuation had no equal-duration plain control on this machine. Extra steps and the auxiliary loss changed together, so do not attribute the gain to alignment.

The first 12 signed-in checks used three examples each from `starter_rephrased`, `equation`, `python` and `equation_rephrased` in that order. Each had its own default conversation, web search off, CPU sampling with seeds 42 through 53 and a 48-token reply budget. All 12 streamed multiple deltas. Each saved answer matched its streamed text and identified the correct checkpoint digest. None exactly matched the expected reply. This small check measures an integration risk. It is not an independent capability benchmark.

The aligned checkpoint SHA-256 was `c6a60489627c0825d4710a26fea1666fe9d37e65fa653fec84ed5fc9d345a4b7`. Leave this checkpoint offline. The default application configuration is unchanged.

### Training on the workspace prompt

With a compact context, the app adds a dated system instruction before the first user message. The pilot had never seen it. On the same 12 prompts, the aligned checkpoint matched 7 replies with the user message alone and 0 through signed-in chat. Changing from sampling to greedy decoding gave the same two counts. The workspace preserved every question. We kept this instruction in the app.

An exploratory pair of 400-step continuations gave 0/12 and 7/12 through the app. Those runs shared a seed but consumed **88,077** and **86,678** supervised tokens. Prompt length affects dropout, which shared the random generator used to sample rows. For the comparison below, a separate CPU generator chose the rows. We verified the same ordered-batch digest and **87,865** supervised tokens on each side. Both runs started at the aligned checkpoint with the same vocabulary, seed 42, batch size 16, initial rate 0.0008, fresh optimizer and alignment weight 0.25. Both ran for 400 steps. Input lengths and dropout masks can still differ.

The workspace run added the compact system message with dates from 13 through 26 December 2026. The comparison used 27 December 2026. The system text was context only. Neither training run included development questions or the 142 wording probes. The replay counts use exact greedy generation through EOS. The 12 signed-in replies use the actual sampling settings and trimmed text. They overlap with development and use a fresh account in a disposable test database.

| Test with the workspace prompt | Original training format | Workspace training format |
| --- | ---: | ---: |
| Signed-in replies | 0/12 | 7/12 |
| Development replay | 30/225 | 144/225 |
| Separate wording | 11/142 | 69/142 |
| ↳ Python | 0/6 | 1/6 |
| ↳ Equations | 0/68 | 34/68 |
| ↳ English readings | 8/34 | 34/34 |
| ↳ Hindi readings | 3/34 | 0/34 |

The ordered row-index SHA-256 was `b230ad50d37004beb8caf73d03257f8348bf46a0b135a479898f9ea22e8d10c8`. The control checkpoint was `97554d292888c5e7f54a6030e1f202cd4349cd6531663a0ceb3ff0cfc2178f71` and the workspace checkpoint was `46982d83bc8d238768fa9cd799b5e992fce59963c7421e30b9fcc56f96b80203`.

All 24 sampled replies streamed in multiple deltas and matched the saved text and model digest. Direct sampling without a system prompt slipped from 7/12 to 6/12. Despite the workspace gain, five of the six separate Python questions were missed. Hindi recall on that wording fell from 3/34 to 0/34. This small, single-seed regression exercise does not establish general instruction following or engineering accuracy. Keep the candidates offline.

To repeat with a trusted copy of the aligned parent, set `PARENT` to its path. A stored historical v2 checkpoint retains its original splitting rules when opened on the current branch. Fresh v3 runs are a different experiment. Use the repository root and a Python environment with the backend test packages and CPU PyTorch.

```bash
python -m medha_local_llm.nivo_pilot --out reports/control --warm-start "$PARENT" --numeric-copy-weight 0.25 --steps 400 --batch-seed 42
python -m medha_local_llm.nivo_pilot --out reports/workspace --warm-start "$PARENT" --numeric-copy-weight 0.25 --steps 400 --batch-seed 42 --workspace-date 2026-12-27
for run in control workspace
do
  export NIVO_PILOT_CHECKPOINT="reports/$run/nivo-v2.pt"
  python -m medha_local_llm.nivo_pilot --replay "$NIVO_PILOT_CHECKPOINT" --workspace-date 2026-12-27
  python -m medha_local_llm.nivo_pilot --replay "$NIVO_PILOT_CHECKPOINT" --workspace-date 2026-12-27 --transfer
  PYTHONPATH=backend:. python -m pytest backend/tests/native_pilot_probe.py -q -s
done
```

The signed-in check verifies the prompt, SSE text, stored answer and checkpoint identity. Passing the check alone says nothing about answer quality. Read the aggregate counts. The source checkpoints and databases remain outside version control.

## Use with a trusted corpus

The starter trainer accepts one complete `User:` and `Nivo:` pair at a time, with historical `Medha:` replies still supported. For multiline content, pass `--format jsonl` and provide one object per line containing only a `messages` list. Messages contain `role` and `content`. Only use examples you have reviewed and have permission to train on. Do not use production chats, raw tools or dataset records that still require split or licence checks.

```json
{"messages":[{"role":"user","content":"What is your name?"},{"role":"assistant","content":"My name is Nivo."}]}
```

```bash
python -m medha_local_llm.train --format jsonl --corpus authored.jsonl --checkpoint reports/new.pt --tokenizer-version 2
```

The trainer keeps the corpus and padded tensors in memory. Overlong examples are rejected. With `--warm-start`, the source model supplies all dimensions and token IDs. Specify its matching tokenizer version. Always write to a different path. Numeric alignment is limited to 512 positions because it materializes a square attention matrix. The development app accepts `MEDHA_EXPERIMENTAL_CHECKPOINT` pointing to the selected checkpoint. It uses sampling by default, so responses may differ from greedy replay.
