# Scientific training data and the Medha–Claude comparison

The December 2026 starter exercises the full-parameter trainer's real input path and provides a frozen, paired scientific evaluation. It supports the first GPU training and restart trial. Useful trillion-parameter pretraining requires a substantially larger, more diverse reviewed corpus, and instruction tuning on scientific answers.

## What went into the starter

The verified archive contains **3,912,768 training tokens** across 2,277 records and **449,816 validation tokens** across 269 records. The native vocabulary has 32,768 entries, with a minimum frequency of two training occurrences per learned merge. The gzipped archive is 3,793,108 bytes. Its SHA-256 is `6f0b453a88cd7bdd0c5aa6ce9f7e41c7b455698877546d7ed71572953db26707`. The total training volume and the concentration on Earth science limit the conclusions that can be drawn from this starter.

| Source | Selection and purpose |
| --- | --- |
| 590 research papers | English research articles from nine Copernicus journals, published in 2024. Topics include hydrology, climate and ocean modeling, atmosphere and geospace measurements, wind energy, ice and Earth surface processes. |
| 15 research-methods lessons | Reviewed excerpts from four Carpentries curricula cover reproducible data analysis, plotting, spreadsheets and queries. |
| 88 original worked examples | 64 training and 24 validation documents in separate problem families cover measurement, physical quantities and numerical methods. The examples are synthetic and have not undergone independent expert review. |

Each included paper identifies its authors, DOI and CC BY 4.0 licence in the publisher XML. The replay tool verifies both the original file hash and the extracted text hash. It extracts author-written prose and excludes figures, tables, displayed quotations, formatted equations and reference lists. Formulas and diagrams therefore need a separate future collection. The release retains the author credits, licences, source links and adaptation notices. The research-methods collection pins each lesson revision, licence text and selected line ranges. [Publisher policy](https://www.publications.copernicus.org/services/) · [Pinned paper sources](../datasets/scientific_papers/sources.lock.json) · [Lesson provenance](../datasets/research_methods/README.md)

The frozen split places 535 papers in training and 55 in validation. Seven Earth Surface Dynamics papers form a held-out journal slice. Other journals contribute a deterministic sample to validation. Whole papers stay together. The corpus builder rejects normalized duplicates and cross-split copied passages. The tokenizer learns exclusively from the training split. The archive check re-encodes the audited documents and compares their token-stream hashes with the exact files sent to the cluster. It also screens the training and validation text against the public and private evaluation prompts, evidence and reference answers. These checks cannot detect every paraphrase or establish that an external comparison model has never seen similar material.

## Use the archive on AWS or Yotta

Transfer `medha-science-data.tar.gz` to private shared storage available to every training rank. Retain the accompanying `receipt.json` for the original SHA-256. After verifying that digest on the cluster, extract the archive into an empty directory.

```sh
sha256sum medha-science-data.tar.gz
mkdir medha-science-v1
tar -xzf medha-science-data.tar.gz -C medha-science-v1
export CORPUS_DIR="$(realpath medha-science-v1/data)"
```

The archive includes train and validation streams, the tokenizer, their manifest, an inventory of hashes and source attribution. Run the two-GPU readiness check before the full-size trial. Use the same extracted data directory when evaluating a resulting checkpoint. [Full-size launch and recovery commands](FULL_PARAMETER_TRAINING.md)

## Rebuild the data with the frozen assessment

Run the following from the repository root in an environment with the project's Python dependencies. The two acquisition commands use the public internet. The remaining steps are local. A changed publisher file or licence fails replay so the new revision can be reviewed. Keep the private cases from the coordinator kit on the operator machine.

```sh
python -m datasets.scientific_papers.fetch --cache reports/publisher-xml --out reports/paper-sources
python datasets/research_methods/prepare.py --download --cache reports/method-cache --out reports/method-sources
python -m scripts.prepare_scientific_release \
  --source reports/paper-sources --source reports/method-sources \
  --holdout evals/research_comparison/cases_public.jsonl \
  --holdout private-study/coordinator/cases.jsonl --out reports/cloud-release
```

To make a new private panel, use `python -m evals.research_comparison.cases --private --out reports/new-panel/cases.jsonl`. Recheck the new bank against the training data and freeze its requests before training or prompt tuning.

## Run the head-to-head after training

The coordinator kit holds two studies: 12 public calibration cases and 24 private instances from 12 additional families. Each participant gets the same evidence, instructions, single attempt, 350-word limit and 1,024-token output budget. Share only the relevant `requests.jsonl` with model operators. Keep `coordinator/` and private reference answers on the evaluation side. Each study covers numerical reasoning, evidence synthesis, experiment design, reproducible analysis and uncertainty or abstention.

With the released tokenizer, the longest public prompt occupies 369 tokens and the longest private prompt 347. All 36 prompts fit the 4,096-token context with the entire output allowance. The integration test with two CPU workers restored an independent small sharded checkpoint and generated the expected response. Full-scale Medha answers and Claude answers are pending.

1. On the original training world size, collect Medha answers directly from the exact sharded checkpoint. The collector verifies checkpoint identity and reads local weight shards without allocating AdamW moments.

   ```sh
   torchrun --nnodes="$NNODES" --nproc-per-node="$GPUS_PER_NODE" \
     --rdzv-backend=c10d --rdzv-endpoint="$MASTER_ADDR:$MASTER_PORT" --rdzv-id="$JOB_ID" \
     -m evals.research_comparison.native_collect --requests private-study/requests.jsonl \
     --checkpoint "$CHECKPOINT_DIR/step-00000002" --data "$CORPUS_DIR" --out medha-answers.jsonl
   ```

2. Supply independently exported Claude answers, or run the optional Messages API collector on an already authorized account. Set `ANTHROPIC_API_KEY` in the environment. Use the exact model identifier returned by the provider. The API can incur charges. No model provider is contacted by the offline evaluation workflow.

   ```sh
   python -m evals.research_comparison.collect --provider anthropic --model "$CLAUDE_MODEL" \
     --requests private-study/requests.jsonl --out claude-answers.jsonl
   ```

3. Freeze model identities, answer files, budgets, date and decoding configuration. Native generation is greedy. The optional API collector uses provider defaults. Record that difference when interpreting the scores.
4. Run `blind`, give an independent judge only the anonymous review packet, and run `score` on the returned judgments. The report includes coverage, failures, ties and a family-level interval on the frozen workload. The public calibration fixture demonstrates the workflow. A claim that Medha exceeds Claude needs results on the trained checkpoint, a named Claude version and independently authored sealed tasks judged by domain experts. [Blinding and scoring instructions](../evals/research_comparison/README.md)
