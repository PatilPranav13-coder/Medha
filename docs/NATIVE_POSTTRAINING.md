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
