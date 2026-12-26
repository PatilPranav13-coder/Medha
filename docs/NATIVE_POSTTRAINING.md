# Native post-training on two measured readings

This is an offline experiment. It asks whether a small Medha decoder can identify the right observation, report a signed difference and recognize missing or contradictory evidence. It uses original synthetic data and randomly initialized native weights. The chat application, active checkpoint, permissions and tool execution paths are unchanged.

## Reproduce the comparison

Use the repository's Python 3.11 and CPU PyTorch environment. Run from the repository root. Choose new output directories for a fresh run. Each training invocation writes the data, four local checkpoints and a validation report. The separate test command uses those saved checkpoints without any updates.

```sh
python -m unittest medha_local_llm.tests.test_posttrain
python -m evals.native_evidence --out reports/evidence-align71 --layers 2 --sft-steps 3600 --sft-lr 0.0008 --alignment 0.16
python -m evals.native_evidence --out reports/evidence-depth71 --layers 4 --sft-steps 3600 --sft-lr 0.0008 --alignment 0.16
python -m evals.native_evidence --out reports/evidence-align71 --test
python -m evals.native_evidence --out reports/evidence-depth71 --test
```

The study fixes the data seed at 421 and defaults to initialization seed 71 and training seed 72. The native v2 byte BPE learns only from supervised training conversations. Each decoder has 64 channels, four query heads, two key/value heads, a 192-token window and zero dropout. Training uses a batch of eight and the evaluator generates up to 32 tokens per response. Expect differences across hardware and library versions.

## What the experiment measures

Each of the 396 panels has a unit and an unordered pair of distinct integer observations. Five questions per panel ask for the first or second specimen, a missing specimen, a conflicting pair or a signed change. Only the values 1 through 12 and six units occur in this study. Specimen labels, order and introductory wording vary. Related examples stay together. The 1,980 rows divide into 1,100 for supervised training, 320 each for preference and online training, 120 for validation and 120 for testing.

- **Supervised fine-tuning (SFT)** learns from the chosen transcript with the existing assistant and tool-call mask. An optional auxiliary loss encourages one attention head to attend to matching tokens in the final question. It is limited to short text chats and adds no serving parameters.
- **[Direct preference optimization](https://arxiv.org/abs/2305.18290) (DPO)** compares summed final-response log probabilities, including the end token, against a frozen copy of the SFT model. It takes 80 steps at 0.0001.
- **[Group relative policy optimization](https://arxiv.org/abs/2402.03300) (GRPO)** starts independently from the same SFT checkpoint. For 80 groups of eight unfiltered samples, a deterministic verifier assigns binary rewards. Each mixed group receives two updates at 0.00005 with a clipped ratio, a frozen reference penalty and group-normalized advantages. Uniform groups cause no update. The study keeps even a zero-update arm for comparison.
- **Ranking** counts how often the chosen answer is more likely than a supplied alternative. A preference for short strings can inflate this score. **Generation** requires a complete, independently decoded answer. It must end normally, parse as strict JSON and match the evidence, including integer, sign, unit and source rows or the precise abstention status.
- **Paired evaluation** changes observations while preserving the task. Swapping readings changes a numerical result. Supplying a missing specimen or resolving a contradiction requires a numerical answer. Every original label must fail its changed question. A pair earns credit only if both responses pass. A constant conflict guess gets 24/120 originals and 0/120 pairs.

The test command checks the dataset version, all five input fingerprints, checkpoint bytes and tokenizer state against the validation report. It checks the original score again during paired evaluation and refuses to overwrite results. These checks catch accidental changes. Local hashes do not establish authorship or prevent a person with write access from replacing a report.

## Local CPU results

Validation used the same 120 records in every run. The first three configurations explored optimization settings. The final two runs hold settings fixed across depths. Scores count correct generated answers, including justified abstentions.

| Layers | SFT steps | SFT rate | Alignment | Initial | SFT | DPO | GRPO |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 900 | 0.003 | 0 | 0 | 0 | 0 | 0 |
| 2 | 3600 | 0.003 | 0 | 0 | 1 | 24 | 24 |
| 2 | 3600 | 0.0008 | 0 | 0 | 24 | 12 | 24 |
| 2 | 3600 | 0.0008 | 0.16 | 0 | 26 | 24 | 27 |
| 4 | 3600 | 0.0008 | 0.16 | 0 | 33 | 0 | 34 |

The held-out comparison fixes both aligned configurations before testing and includes every arm. Ranking and original generation each have 120 trials. The next four columns break down original generation. Changed counts correct answers after the evidence edit. Both counts correct pairs out of 120.

| Layers | Arm | Ranking | Original | Read /48 | Change /24 | Missing /24 | Conflict /24 | Changed | Both |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | initial | 87 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 | sft | 92 | 31 | 0 | 7 | 0 | 24 | 3 | 0 |
| 2 | dpo | 95 | 26 | 0 | 2 | 0 | 24 | 0 | 0 |
| 2 | grpo | 92 | 31 | 0 | 7 | 0 | 24 | 3 | 0 |
| 4 | initial | 87 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4 | sft | 96 | 35 | 0 | 11 | 0 | 24 | 9 | 7 |
| 4 | dpo | 96 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4 | grpo | 96 | 33 | 0 | 9 | 0 | 24 | 12 | 7 |

The two-layer decoder has 124,160 parameters and the four-layer decoder has 222,720. See the [aggregate report](evidence/native-posttraining.json) for hashes, category counts, identical-text counts and actual optimizer updates on PyTorch 2.15.0+cpu.

**No candidate qualifies for chat.** Adding two layers improved supervised generation from 31 to 35 original answers and from zero to seven correct pairs. Neither model answered any of the 48 direct readings or 24 missing-data questions correctly. The reward-trained arm also passed seven pairs. The four-layer supervised and reward-trained arms repeated the same text on 96 pairs each.

In a follow-up inspection of **validation** generations, the four-layer SFT and GRPO models each returned a conflict status 96 times and a measurement object 24 times. Only 24 original validation questions had a conflict. For four-layer DPO, 111 responses failed the end-token, role or encoding check and nine more failed JSON parsing. Ranking alone would miss this. Even random initialization preferred the chosen string on 87 test pairs.

All four two-layer runs share an identical initial checkpoint hash. The earliest reports predate the layer and alignment flags. The table uses the shared two-layer configuration and records disabled alignment as zero. There is one training seed and one narrow task family. This study cannot establish general scientific, coding or conversation ability. Future comparisons need fresh panels and independent tasks now that these scores are known. No live model is selected by this run.

## Using a reviewed native checkpoint

For a checkpoint and tokenizer that fit on one device, run a single arm with a fresh output directory. Use `--device cuda` only on a machine with the required GPU memory. DPO and GRPO also hold a reference model in memory.

```sh
python -m medha_local_llm.posttrain --base reports/evidence-align71/sft.pt --train reports/evidence-align71/dpo.jsonl --validation reports/evidence-align71/validation.jsonl --method dpo --steps 80 --lr 0.0001 --seed 72 --out reports/review-dpo
```

Select `sft`, `dpo` or `grpo` and the corresponding training partition. Use the generated JSONL as the concrete schema example. A standalone run writes a new `candidate.pt` and `metrics.json` with input hashes, step counts, validation before and after, and the output fingerprint. It will not publish a candidate when all reward groups are uninformative.

Before using other data, follow the [review guide](MEDHA_CONSTITUTION.md). The loader accepts a restricted version 1.0.0 preference record with a record ID, source split, prompt messages ending in a user turn, distinct chosen and rejected strings, a preference reason and reviewed provenance. Include source dataset, revision and record ID, split, pipeline version, declared and underlying licences, an approved use decision, duplicate cluster and the hash from `preferences.content_digest`. An approval string alone cannot prove permission. Review the source manifest independently. Keep related content together across the whole corpus, including earlier pretraining.

Training and validation are checked together for repeated record IDs, normalized prompts and cross-split clusters. For verified measurements, `source_metadata.evidence` must agree with the table in the prompt and the preference labels. GRPO requires that verifier. Text-only pairs support SFT and DPO ranking without an automatic correctness score. Training text never invokes tools or runs generated code. Keep input data, weights, individual responses and private review records out of Git.

## Learning which row supports an answer

The first study identified a problem that token matching alone cannot resolve. A numeral can identify a row, be its measured value, or occur in a different row. The model also needs to distinguish absence from conflicting evidence. This follow-up compares three training methods on a native decoder with three layers on a fresh set of examples. It leaves all earlier scores intact.

### Matched training

Run from the repository root. The study writes under a new local directory and will not replace an existing run or held-out result.

```sh
python -m unittest medha_local_llm.tests.test_source_supervision
python -m evals.native_binding --out reports/binding133 prepare
python -m evals.native_binding --out reports/binding133 control
python -m evals.native_binding --out reports/binding133 guided
python -m evals.native_binding --out reports/binding133 fields
python -m evals.native_binding --out reports/binding133 test
```

All arms use one initial checkpoint, tokenizer, batch order, context window and learning rate. Each takes 2,400 AdamW steps with a batch of eight at 0.001. Each decoder has 175,104 parameters. The control predicts the assistant's response using the native loss mask. The guided arm also learns an attention target on two heads at the final specimen name in the question. The heads refer to separate observation rows. In the first block the target is the corresponding name. In the second it is the measured value. An unrelated row points to the user marker in either block, giving each head a way to indicate absence. Each block's cross-entropy loss has weight 0.4.

The initial comparison plan contains the control and guided arms. A follow-up **fields** arm was added after examining their validation scores and before testing. On validation, the guided arm identified all 48 correct source rows but generated just three correct values and eight correct units. No direct reading had all three correct. The control abstained on all 48. To test whether a more specific training signal helps, the third arm starts again from the same initial weights. It adds a last-block attention target for each copyable measurement and unit (weight 0.4) and extra next-token loss for those fields (weight 0.2). The two-row training format requires single-token copied values and units. Numerical differences are excluded from copying because they require computation. Training records with no measurement provide no field targets.

These targets exist only during training. The experimental loss expects the specific two-row transcript format. It relies on a final question ending in a specimen name. Ordinary inference uses the unchanged native decoder. No grading metadata, added parameters, forced JSON, output correction or verifier feedback enters generation. The scorer compares the completed response to the expected value, unit, source rows or abstention using the original verifier.

### How to interpret the scores

The data generator uses eight specimen names, six units and readings 13 through 28. Each of the 120 unordered number pairs stays in one split across all units. The 72 training pairs cover all six units and five question types for 2,160 records. The 24 validation and 24 test pairs each appear with a single unit and all five question types, giving 120 records per split. Every value in the new panels exceeds the previous study's maximum reading. The tokenizer learns only from the training records.

The held-out comparison reports the original score, changed-evidence score and their intersection for each category. It uses the original study's perturbations, including a previously unseen alternate specimen name when resolving conflicts. A second check asks about each named specimen and an absent label while keeping both readings fixed. All three responses must pass for a table to count. Only complete identical strings count as repeats. A separate transfer check replaces all eight known specimen names with other names absent from training. It preserves the requested specimen, evidence and expected output. The arms in this comparison share the same data and initialization. Comparing these numbers directly with the earlier two- and four-layer runs would confound data, seed, optimizer settings and architecture.

### Results on one CPU training seed

| Training | Validation /120 | Original /120 | Changed /120 | Both /120 | All three /24 | Renamed /120 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| control | 24 | 25 | 0 | 0 | 0 | 0 |
| guided | 48 | 50 | 1 | 0 | 0 | 0 |
| fields | 63 | 65 | 25 | 14 | 3 | 0 |

The fields run improved from 25 to 65 correct original answers compared with the matched control. It identified 24 missing specimens, 24 conflicts, 16 direct readings and one signed change. On 48 direct readings it supplied 48 correct units and 48 correct source lists, but only 16 correct values. Choosing the right source is insufficient if the answer transcribes its measurement incorrectly.

**None of these candidates qualifies for live chat.** The fields run got both versions right for 14 of 120 pairs. That includes six direct readings and eight cases where a missing reading became available. Resolving a conflict also introduced a new label, so that category cannot isolate sensitivity to the evidence alone. Every run scored zero after all specimens were renamed. Unseen names can also change token count and relative positions. The current comparison does not separate those effects.

The [aggregate report](evidence/native-binding.json) includes data, tokenizer and model fingerprints. All 175,104 parameters in each final checkpoint were finite and differed from initialization. The three scores come from a shared synthetic task family and a single initialization. They provide no estimate of production capability or scientific accuracy on real documents.

## How much does the wording matter?

A follow-up diagnostic on the previous **validation** questions rotated the eight familiar names and the fields model still scored 63/120. Substituting single letters kept all prompts at 105 tokens and reduced its score to 24/120. Adding a short request without changing the names increased the prompts to 122 tokens and reduced the score to zero. This motivated a separate matched experiment. Neither diagnostic establishes a cause on its own.

### Reproduce the variation study

```sh
python -m evals.native_binding --out reports/variation133 prepare-variation
python -m evals.native_binding --out reports/variation133 fixed
python -m evals.native_binding --out reports/variation133 varied
python -m evals.native_binding --out reports/variation133 test
```

The new comparison uses readings 31 through 46. All 120 unordered pairs are disjoint from both previous studies. The split again has 2,160 training records, 120 validation and 120 test records. Both decoders use the same new tokenizer fitted on the fixed training records, initial weights, 2,400 steps, field supervision and batch order. Each has 175,296 parameters. The changed vocabulary size accounts for the difference from the earlier comparison.

The varied arm applies deterministic sampling to the training inputs. With probability 0.75, replace all sample names in a record consistently with one- to eight-letter labels. Independently, with probability 0.75, append an incidental identifier to the introduction. Neither transformation changes a reading, the expected answer or the ordering of the examples. The study fingerprints both the original partitions and the transformed prompts.

The transfer checks isolate different sources of variation at evaluation time. They replace names with unfamiliar single letters, other words or names drawn from a set with shared endings. A fourth check changes only the request length and wording by appending a fixed sentence. Each column below is a different view of the same held-out panels. The counts cannot be combined as independent trials.

| Training | Original | Changed evidence | Both | Single letters | New words | Shared endings | Longer request |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed | 70 | 30 | 13 | 24 | 0 | 0 | 0 |
| varied | 50 | 6 | 1 | 27 | 39 | 42 | 41 |

All columns are out of 120. The [aggregate results](evidence/native-variation.json) include the breakdown by task, full input fingerprints, repeated text counts and an additional comparison using the earlier study's eight alternative names. The varied training data contained 2,568 distinct specimen names. Training prompt lengths ranged from 105 to 136 tokens, compared with 105 tokens throughout the fixed set.

**Do not promote either model.** The varied model was less brittle on unfamiliar wording but lost 20 correct answers on the original format. On the new-word panel, 38 of its 39 correct answers were abstentions for missing or conflicting readings. It copied zero of the 48 direct readings correctly. The matched fixed model copied 22 readings on the original panel and the varied model copied two, despite getting all 48 units and all 48 source lists right in both cases. Only three fixed tables and zero varied tables passed all three same-table queries. Name and length variation were combined during training, so this experiment does not identify their separate effects.

The first scoring attempt stopped when a numerical response to a missing-data question triggered an invalid field lookup. The correction limits the field breakdown to direct readings. A fabricated number still fails the complete answer check. Both frozen checkpoints and all partition fingerprints were unchanged for the completed comparison.
