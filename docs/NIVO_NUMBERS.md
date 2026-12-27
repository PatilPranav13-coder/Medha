# Nivo pilot experiments, 27 December 2026

Use the decimal continuation for follow-up experiments on this branch. It improved two-digit copying and structured Python tasks, with weaker results on new phrasing. All models here have 1,091,232 parameters. No model was deployed.

## What changed

The refined pilot from PR #83 used an 8,192-entry v3 tokenizer and 192-token context. A warm start trained for 1,400 steps on distinct chat contexts. An attention alignment term with weight 0.03 encouraged the model to copy input numbers. On the original and reserved scalar Python prompts, it copied all 99 numbers represented by two separate digit IDs and missed all 27 represented by a single merged ID.

The next run used the same vocabulary, byte IDs and merge table, with an opt-in v3 profile that encodes ASCII decimal pieces as individual digits. It ran 480 more steps on 16,408 examples with more corrections, list programs and short Python prompts relative to formulas. The profile is serialized with the model. Use this branch or later code to load it. The old checkpoint and its original tokenization are preserved. Validation loss fell from 5.696 to 0.00916 during the first run and ended at 0.00385 on the decimal profile. Loss depends on tokenization.

A separate CPU pilot learned a new v3 vocabulary from the training partition, then started with random weights. General pretraining processed 163,840 tokens sampled with replacement, about 1.95% of the training stream by volume. Fixed-window validation loss at steps 80, 160, 240 and 320 was 6.796, 6.438, 6.241 and 6.148. Two 240-step chat runs started from that exact checkpoint. The second adds one 128-token pretraining window per update at half weight, using a separate random generator. Chat validation losses ended at 0.986 and 0.805 respectively. Neither short run produced a capable model.

## Evaluation

Each score requires an exact reply including the end token. Cached greedy generation from the prompt alone matched the full causal exact-match totals in every group. The evaluator also checks scalar arithmetic on fixed inputs and compares list syntax trees to authored references. It never executes generated code. The equations test substitution and ordering only. The 1,349 prompts informed development, including the decision to test digit encoding. Treat these as regression checks.

| Scored prompts | Previous | Continued | Decimal | Fresh + chat | Fresh + chat and text |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original two-digit Python | 0/36 | 27/36 | 36/36 | 0/36 | 0/36 |
| Original two-digit substitutions | 0/32 | 16/32 | 32/32 | 0/32 | 0/32 |
| Reserved values in Python | 0/90 | 72/90 | 90/90 | 0/90 | 0/90 |
| Reserved values in substitutions | 0/80 | 56/80 | 80/80 | 0/80 | 0/80 |
| Two-digit multiply then add or subtract | 0/84 | 39/84 | 72/84 | 0/84 | 0/84 |
| List filtering, counting, summing and squaring | 0/224 | 142/224 | 207/224 | 0/224 | 0/224 |
| Starter replies | 5/9 | 8/9 | 8/9 | 0/9 | 0/9 |
| Additional starter variants | 13/27 | 22/27 | 21/27 | 0/27 | 0/27 |
| First or latest corrected voltage | 0/28 | 11/28 | 28/28 | 0/28 | 0/28 |
| English recall | 68/68 | 68/68 | 68/68 | 10/68 | 6/68 |
| Hindi recall | 68/68 | 68/68 | 68/68 | 8/68 | 8/68 |
| Legacy Python and equation scenarios | 20/22 | 14/22 | 16/22 | 2/22 | 2/22 |
| Other single-digit Python | 96/105 | 86/105 | 98/105 | 6/105 | 1/105 |
| Other single-digit substitutions | 476/476 | 476/476 | 476/476 | 28/476 | 11/476 |
| Total | 746/1349 | 1105/1349 | 1300/1349 | 54/1349 | 28/1349 |

## Retaining general text during chat fine-tuning

Mean next-token cross-entropy in nats on up to 256 predictions per held-out document. Lower is better. Test counts reflect text prefixes, not free-form answers. All three columns use the same tokenizer and document prefixes.

| Source | Documents | Predictions | Pretrained | Chat only | Chat with general text |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 43 | 1124 | 8.618 | 9.611 | 8.554 |
| Python modules | 7 | 1792 | 7.416 | 9.129 | 7.408 |
| English papers | 23 | 5888 | 7.073 | 8.723 | 7.111 |
| Marathi | 27 | 693 | 8.646 | 9.579 | 8.462 |
| Japanese | 18 | 917 | 8.481 | 10.077 | 9.742 |
| Simplified Chinese | 12 | 666 | 8.577 | 10.096 | 9.627 |
| Tamil | 32 | 836 | 9.395 | 10.429 | 10.890 |
| Malayalam | 27 | 937 | 8.909 | 10.310 | 10.596 |
| Arabic | 31 | 785 | 9.823 | 10.496 | 10.016 |
| All | 220 | 13,638 | 7.920 | 9.367 | 8.275 |

General-text replay reduced the average loss increase after fine-tuning, although Tamil and Malayalam got worse. It also lowered the fresh model's task score from 54 to 28. Keep replay experimental. The decimal pilot lost four of the original 22 scenario successes, and its extra starter variants scored one below the first continuation.

## Independent wording check

After the final optimizer update we authored 190 additional prompts and checked prompt disjointness against both chat recipes and all previous task sets. These reuse the ten reserved numbers and the task types. We measured exact causal predictions including EOS. These results were not used for further training.

| New prompt family | Previous | Continued | Decimal |
| --- | ---: | ---: | ---: |
| Scalar Python | 0/30 | 24/30 | 29/30 |
| Scale then add or subtract | 0/20 | 0/20 | 0/20 |
| List programs | 0/80 | 33/80 | 60/80 |
| Reversed substitutions | 0/40 | 0/40 | 11/40 |
| Reworded corrections | 0/20 | 3/20 | 1/20 |
| Total | 0/190 | 60/190 | 101/190 |

Treat this as evidence of sensitivity to phrasing. General software development, open conversation and multilingual instruction following need separate evaluations. The next useful data should vary operations, phrasing, code structure, units and dialogue history. Reserve new task families before changing the model again.

## Data and split boundaries

The licensed text run uses two existing [Common Pile arXiv](https://huggingface.co/datasets/common-pile/arxiv_papers) engineering shards. Each included record has to carry a CC0 1.0 publisher label, a matching URL and a matching license notice. The language samples are local Debian GTK 3 translations, subject to the GTK package notices and translator credits in the catalogs. Project Python modules come from the authorized local source tree at merge commit 6e1a92d. Use reviewed, appropriately licensed inputs only. The script does not independently clear rights or detect secrets. No external data requests are made. Text, source shards and weights stay out of Git.

A deterministic hash holds translations of a source key, a paper ID without revision suffix, or a whole module in one partition. The builder discarded 86 repeated IDs, normalized text duplicates or empty records. It retained 3,670 training documents (8,408,665 tokens), 173 validation documents (424,805 tokens) and 220 test documents. The tokenizer learns only from training rows, then the stream manifest pins its state and the token files. The test rows never enter those streams. Normalization catches exact repeats, but copied passages, near duplicates and paraphrases can still cross splits. Scientific English dominates this mix. Short translated UI strings provide limited evidence about fluency.

The initial continuation and both short chat fine-tunes have the same 16,964 distinct training contexts. Validation uses 132 questions with values 26, 39, 55 and 71. The 68 original questions reserve simple code answers and ordered equation pairs for 12, 23, 37 and 48. Those individual values can occur in other tasks. A stricter group reserves 16, 64, 21, 34, 46, 57, 68, 79, 83 and 92 from all current chat training rows. This does not imply absence from pretraining or tokenizer fitting. Validation and test use related task families. The nine response intents use familiar replies with new wording.

## Reproduce locally

Use the existing CPU model environment from the repository root. Choose unused output paths. The earlier checkpoint is the refined pilot from PR #83, SHA-256 `65d51fd0e5303af24ac1493fbeab2155d948b4dd238ef26e46859b2bba75f38e`. Verify downloads against their release checksums. These are independent research pilots, outside the default app deployment.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.prepare_nivo_mix --papers "$POOL/00001_arxiv-papers.jsonl.gz" "$POOL/00002_arxiv-papers.jsonl.gz" \
    --locales /usr/share/locale --code backend/app --out mix
python -m medha_local_llm.pretrain_1b --data mix/streams --preset pilot --sequence 256 \
    --micro-batch 2 --accumulate 1 --lr .001 --warmup 10 --schedule-steps 320 --steps 320 \
    --save-every 80 --eval-batches 12 --checkpoint pretrain.pt --export pretrained.pt \
    --device cpu --no-activation-checkpointing
python -m medha_local_llm.nivo_numbers pretrained.pt --out fresh --steps 240 --learning-rate .0015
python -m medha_local_llm.nivo_numbers pretrained.pt --out replay --steps 240 --learning-rate .0015 --replay-data mix/streams
python -m medha_local_llm.nivo_numbers "$REFINED" --out continued --steps 1400 --learning-rate .0008
python -m medha_local_llm.nivo_numbers continued/nivo-numbers.pt --out decimal --consolidate --steps 480 --learning-rate .00045
python -m medha_local_llm.nivo_numbers "$REFINED" --evaluate before.json
python -m scripts.eval_nivo_languages pretrained.pt mix/mix.jsonl > lang-pretrained.json
for run in fresh replay continued decimal; do
    python -m medha_local_llm.nivo_numbers "$run/nivo-numbers.pt" --evaluate "$run.json"
done
for run in fresh replay; do
    python -m scripts.eval_nivo_languages "$run/nivo-numbers.pt" mix/mix.jsonl > "lang-$run.json"
done
```

The chat trainer now accepts a separate validation corpus in the same format. It computes masked token-weighted cross-entropy at step zero, at each validation interval and at the final step. It restores training mode after scoring. The optional deduplication flag rejects conflicting answers for one normalized prompt. Validation does not automatically choose checkpoints. The 25-step demo with no validation is a basic installation check. A fresh 512-token default context does not extend old checkpoints. Oversized requests to the experimental local API receive HTTP 422 before inference.

Run the separate check with `python -m scripts.audit_nivo_numbers "$REFINED" continued/nivo-numbers.pt decimal/nivo-numbers.pt`. The unpublished assets map the continued and decimal models to `nivo-numbers.pt` and `nivo-decimal.pt`. The other checkpoints are pretrained.pt, fresh-sft.pt and replay.pt. The combined report contains aggregate scores, data fingerprints and training provenance.

### Input fingerprints

- GTK catalog package libgtk-3-common 3.24.49-3.
- First input shard SHA-256 eb6aa0b36afce226b20485d96a272950557e96fa59811021660b4875ff5e82dd
- Second input shard SHA-256 3bd6792a78a3f31cfea08813b67c75a59376ff86cee0de484b4032b84afe83c5
- Pretraining mix SHA-256 5df4cd93f9bd5778561e9d71e8012ae7d81a96b33a03658003fc60fe6ef718b6
- Frozen pretraining tokenizer SHA-256 204229eed8e759417c8ff8fd32ee8dbd1e02baf75649a8ca545fd26e4c9ccc53
- Decimal checkpoint SHA-256 c8a5acdd6e844b9241804b702fcbc3f45334b7099b239b364146094e59cdda33
