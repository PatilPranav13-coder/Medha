# Training the final two blocks of the 100-layer Nivo Transformer

These experiments use the 12,318,075-parameter local research model. They have no effect on the production service. The [English readout report](NIVARU_ENGLISH.md) covers the first stage, including the eight earlier reasoning failures. The next two stages train the Transformer directly.

## Training design

We cached the output of blocks 1 through 98, then trained 203,136 parameters in blocks 99 and 100. Both blocks updated query, key, value, attention output, SwiGLU gate, up and down projections, and both normalization weights. The first 98 blocks, token embeddings, vocabulary projection, final normalization and specialized readouts stayed frozen. Checkpoint verification compares the changed tensor names, checks finiteness and reloads the weights. The model uses a 192-token context.

Each run used the same 505 short training conversations. They include 384 evidence questions with equal numbers of Yes, No and Unknown answers. The other 121 teach informal replies. Each batch has 20 supervised examples and ten replay examples sampled with replacement from 256 earlier training chats. The objective combines cross-entropy on assistant tokens with three times the KL divergence from the incoming model's predictions on replay. We used AdamW, gradient clipping at 1, cosine learning rate decay and seed 260. The implementation selects the lowest validation loss among checks every 50 updates and the last update.

The validation and test splits each contain 24 evidence questions about new names and properties and 35 alternate prompts for the same social replies. Full supervised prompts are disjoint across the Transformer splits. The separate dialogue readout was trained on the phrase inventory. We explicitly disable it for the neural test. The second experiment was motivated by test results from the first, so treat the repeated test as a development measurement.

| Stage | Updates | Initial learning rate | Best step | Validation loss | Correct next tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| English checkpoint, before Transformer tuning | 0 | — | — | 11.129 | 21/531 |
| First neural run | 350 | 0.0006 | 350 | 2.327 | 355/531 |
| Second neural run, continuing the first | 300 | 0.0008 | 300 | 1.838 | 411/531 |

## What the Transformer learned

The following measures use the model with the entire optional readout disabled. Complete answers must match the reference token sequence and terminate correctly. Token scores use the reference answer prefix at each position. They can rise even if the generated answer diverges on its first word.

| Unassisted generation | Before | 350 steps | 650 steps |
| --- | ---: | ---: | ---: |
| Evidence questions, exact | 0/24 | 14/24 | 15/24 |
| Evidence tokens | 0/72 | 62/72 | 63/72 |
| Informal replies, exact | 0/35 | 0/35 | 3/35 |
| Informal reply tokens | 20/459 | 301/459 | 351/459 |
| Original eight failures, exact | 0/8 | 2/8 | 2/8 |
| Structured variations, exact | 0/63 | 11/63 | 9/63 |
| Structured variation tokens | 38/212 | 135/212 | 135/212 |

The neural model alone answered the pass requirement and the ability exclusion correctly in both runs. These tiny sets cannot show whether the model consistently applies those rules. The 63-case score went down in the second run even as validation loss improved. The two runs had identical aggregate next-token accuracy on those 63 cases. That accuracy hid changes in complete answers.

## Evaluation with the English readout

Use the English checkpoint as the comparison baseline. Keep both further neural updates experimental. The broad evaluation uses generated history for retention and a separate fixed-history suite for final answers. No test prompts were added to the neural training sets.

| Generated result | English | 350 steps | 650 steps |
| --- | ---: | ---: | ---: |
| Earlier reasoning failures | 8/8 | 8/8 | 8/8 |
| Structured variations | 63/63 | 63/63 | 63/63 |
| Changed openings and corrections, all turns | 14/16 | 12/16 | 12/16 |
| Changed openings and corrections, final answer | 16/16 | 16/16 | 16/16 |
| Repeated-intent chats, duplicates in 15 turns | 0 | 0 | 0 |
| New mixed English chats, phrase matches | 9/15 | 9/15 | 10/15 |
| Less structured questions | 1/8 | 1/8 | 1/8 |
| Completed preference edits in the supplemental test | 4/8 | 3/8 | 3/8 |

In the second neural run the bare model completed 33 of the 35 social test turns before the token cap. Four matched one of the five response choices for the right intent after stripping case and punctuation. Counting all five alternatives this way raises the score from three to four. It still leaves a large gap between learning likely next tokens and sustaining natural conversation.

The first neural run scored 866/1,050 on retention, down from 902. It lost 43 previous successes and gained seven. Its fixed-history results slipped from 2,141/2,281 to 2,123/2,281. Names and conversational memory were particularly sensitive. The supplemental JSON provides the full per-suite comparison of all three checkpoints. The retention scripts compare each neural candidate with the English checkpoint. Treat regression losses as a blocker for using these weights by default.

## Reproduce on CPU

Download `nivaru-logic.pt` from the [prior research draft](https://github.com/PatilPranav13-coder/Medha/releases/tag/untagged-d2232ae11a53af764cc8). The new unpublished draft contains the three descendants, aggregate measurements, checksums, and supplemental evaluation scripts. Verify each draft in its own directory with `sha256sum -c SHA256SUMS`. Keep the weights outside Git. In the commands below, set `D` to the new draft download directory and stage a verified copy of the parent in the repository root or adjust the paths. Use fresh output paths.

| Checkpoint | SHA-256 |
| --- | --- |
| `nivaru-logic.pt` | `744325cbcc80c8c18965b8fa121bc9361c8d701bfbae11003b121c639104a2f2` |
| `nivaru-english.pt` | `22164c98eb706592c14f06b86f1fb711a7d0f28d837996cdf8ce67ad020535e5` |
| `nivaru-core.pt` | `9f6e48eee874d62c69c6d06a11c4ea574753fd474c24b02cd2e0271ab87c9faf` |
| `nivaru-core2.pt` | `6bdcb13d360dc9307be2c8f75e2ad4c9305ab3217b655bd6e4f3316794b3a197` |

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD"
python -m medha_local_llm.train_conversation nivaru-logic.pt --out english.pt
python -m medha_local_llm.train_core english.pt --out core.pt
python -m medha_local_llm.train_core core.pt --steps 300 --rate 0.0008 --out core2.pt
python -m unittest medha_local_llm.tests.test_conversation medha_local_llm.tests.test_core
python -m scripts.audit_core english.pt core.pt core2.pt
python "$D/freeform.py" english.pt core.pt core2.pt
python -m scripts.audit_reasoning nivaru-logic.pt english.pt core.pt core2.pt
python "$D/fresh.py" nivaru-logic.pt english.pt core.pt core2.pt
python "$D/unseen.py" nivaru-logic.pt english.pt core.pt core2.pt
python -m scripts.audit_inference english.pt core.pt core2.pt
python -m scripts.audit_recovery english.pt core.pt core2.pt
python "$D/retention.py" nivaru-logic.pt english.pt
for file in core.pt core2.pt
do
  python "$D/retention.py" english.pt "$file"
done
for file in english.pt core.pt core2.pt
do
  python -m scripts.audit_depth "$file"
done
```

The recorded runs used PyTorch 2.15.0+cpu, a single training thread and fixed seeds. The English readout and the first Transformer fine-tune were each repeated byte for byte here. Other systems may differ. All training data was locally authored or generated. No private chat records or external datasets were used.
