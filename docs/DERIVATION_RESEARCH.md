# Derivations in Medha's scientific training data

The release adds 208 CC BY 4.0 research articles to the previous 953-paper collection. The five source collections together contain 1,161 papers, 15 research-methods lessons and 88 original worked examples. Physics and materials contribute most of the new data. Chemistry has only nine new articles and one of them is in validation. Performance on this split cannot establish broad chemistry proficiency. [Previous equation-bearing release](EQUATION_RESEARCH.md)

The packaged train split contains **9,088,138 tokens in 4,776 records**. Validation contains **1,177,589 tokens in 624 records**. The new papers contain 401 marked transitions and 7,571 mathematical relations. The cumulative streams contain 10,797 explicitly marked relations within 24,395 math spans. Earlier papers with plain-text mathematics do not contribute to those marked-expression counts.

## What a marked passage contains

Each new article includes a pair of distinct mathematical relations with an explicit mathematical operation in the intervening author prose. The extractor works on ordered JATS paragraphs and display equations in the same section. It retains supported publisher MathML and omits unsupported formula paragraphs. It breaks a candidate chain at figures, tables and section boundaries. It marks accepted excerpts in their original location without duplicating them. A selection can describe a substitution, limiting argument or model assumption. Some excerpts refer to earlier numbered equations outside the marked text. Establishing that a step is complete or mathematically valid requires domain review. Counts refer to occurrences.

| New field | Train papers | Validation papers | Marked transitions | Examples in the added papers |
| --- | ---: | ---: | ---: | --- |
| Physics | 37 | 5 | 68 | Torsion-pendulum measurement and the relation between measured extrema and attenuation. [Article](https://doi.org/10.3390/s23104787) |
| Chemistry | 8 | 1 | 12 | Reducing expressions for adsorption kinetics. [Article](https://doi.org/10.1021/acs.langmuir.5c01726) |
| Materials | 112 | 16 | 265 | Conditions for interchanging differentiation and unit-cell integration in viscoelastic composites. [Article](https://doi.org/10.3390/ma16113974) |
| Engineering | 26 | 3 | 56 | Substituting a model relation into a heat-exchanger fouling calculation. [Article](https://doi.org/10.3390/e25070962) |

Each source pin carries its versioned PMC accession, DOI, split, source hashes, retained expression counts, passage count and ordered passage hash. Author credits, licence, source URL and modification notice ship in the archive. Both article metadata and article-level XML licensing are checked on replay. [Source lock](../datasets/multidisciplinary_papers/derivations.lock.json) · [NLM open data](https://pmc.ncbi.nlm.nih.gov/tools/pmcaws/)

## Use the release on an existing AWS or Yotta allocation

Copy `medha-science-data.tar.gz` and its receipt to the training volume. Keep the separate coordinator ZIP on the evaluator's machine. Run the following from the repository checkout with the archive in the working directory. The verifier decodes each native split with its packaged tokenizer and compares each new source's ordered derivations with its recorded digest.

```sh
echo '115bafe43e46295fc9f04b78456af7b946baf5a14c854f8e6c4c1c59c758ce0e  medha-science-data.tar.gz' | sha256sum -c -
mkdir medha-science-derivations
tar -xzf medha-science-data.tar.gz -C medha-science-derivations
python -m scripts.verify_equation_streams --root medha-science-derivations
export CORPUS_DIR="$(realpath medha-science-derivations/data)"
torchrun --standalone --nproc-per-node=2 -m medha_local_llm.check_training_cluster \
  --output-dir /private/shared/medha-probes
```

The cumulative corpus has its own training-split tokenizer and fingerprint. Start a fresh run in a new checkpoint directory. The corpus supports ingestion tests, training pilots and comparisons of data quality. A dense trillion-parameter pretraining run would need a much larger corpus, an allocated cluster and a compute budget. [Full-parameter training configuration](FULL_PARAMETER_TRAINING.md)

## Rebuild the cumulative archive

On the delivered archive, the native decoder recovered all 362 training and 39 validation derivation excerpts. The ordered digests matched the extracted articles. A CPU model with 1,079,456 parameters completed one optimizer step, saved a checkpoint, restored it in a fresh process and completed its second step. No full-size training run or model comparison was measured.

Prepare the four earlier source directories using the previous release guide. Unpack the coordinator kit into a **private** working directory. Prepare the new sources and run the packaging command below with all eight case banks. Add `--offline` to the first command to replay a populated XML cache. The package checks the held-out banks for literal overlap using the existing leakage checks. Paraphrased overlap and prior exposure of an external model remain possible.

```sh
python -m datasets.multidisciplinary_papers.prepare \
  --lock datasets/multidisciplinary_papers/derivations.lock.json \
  --cache reports/derivation-xml --out reports/derivation-papers
python -m scripts.prepare_scientific_release \
  --source reports/paper-sources --source reports/method-sources \
  --source reports/four-field-sources --source reports/equation-papers --source reports/derivation-papers \
  --holdout public-study/coordinator/cases.jsonl --holdout private-study/coordinator/cases.jsonl \
  --holdout fields-public/coordinator/cases.jsonl --holdout fields-private/coordinator/cases.jsonl \
  --holdout inverse-public/coordinator/cases.jsonl --holdout inverse-private/coordinator/cases.jsonl \
  --holdout derivations-public/coordinator/cases.jsonl --holdout derivations-private/coordinator/cases.jsonl \
  --out reports/science-derivations
```

## Test scientific reasoning head to head

All 44 new cases completed a dry run through matched requests, concealed answer order, scoring and the final report using fabricated reference answers. The longest new private prompt used 626 native tokens, leaving room for the full output allowance in the 4,096-token context. Real-model wins, ties and losses are unmeasured.

The extension adds four public calibration problems and 40 private instances, with five variants per private family. The complete kit has 24 public and 160 private cases across 68 families. Variants of the same family share a method. Use family-level outcomes to avoid treating all variants as independent evidence.

| Field | New private tasks |
| --- | --- |
| Physics | Infer mode coupling and choose the correct eigenvalue branch. Integrate a camera's exposure over Brownian motion and separate localization noise from blur. |
| Chemistry | Solve finite-reservoir dye binding and reject an infeasible concentration root. Infer a relaxation rate and recycle fraction from two steady-flow experiments. |
| Materials | Recover electrical loading parameters of a ceramic, including the polarity ambiguity. Derive creep compliance from a relaxation experiment and distinguish its time constant. |
| Engineering | Separate identifiable gain products from individual gains in a feedback loop. Find a low-voltage feeder's fold and use dynamic stability to select a root. |

Both models receive the same exhibits, a single attempt, a 600-word limit and a maximum of 1,800 generated tokens in the two new panels. Each answer supplies a predictive law and final numeric results with units. The arithmetic checker interprets a small set of scalar operations and tests the law at eight withheld settings. It separately checks requested quantities, units and exhibit IDs. Equivalent expressions can pass. A blinded domain reviewer judges the derivation, assumptions and proposed discriminating experiment. An eight-point check alone cannot prove a law or the accuracy of an explanation.

Unpack the coordinator kit and give each model operator only the corresponding `requests.jsonl`. Keep private exhibits, probes, reference answers and judgments out of training, retrieval and prompt development. Exact private instances are generated locally. Problem families and their generators are public. Independently authored cases are needed to test transfer to new families. Collect both answer files on the frozen panel and record the exact checkpoint, Claude model ID, decoding settings and failures. The following commands assume authorized model endpoints and a trained checkpoint. Claude API calls may incur charges.

```sh
torchrun --nnodes="$NNODES" --nproc-per-node="$GPUS_PER_NODE" \
  --rdzv-backend=c10d --rdzv-endpoint="$MASTER_ADDR:$MASTER_PORT" --rdzv-id="$JOB_ID" \
  -m evals.research_comparison.native_collect --requests derivations-private/requests.jsonl \
  --checkpoint "$CHECKPOINT" --data "$CORPUS_DIR" --out medha-answers.jsonl
python -m evals.research_comparison.collect --provider anthropic --model "$CLAUDE_MODEL" \
  --requests derivations-private/requests.jsonl --out claude-answers.jsonl
python -m evals.research_comparison blind --run derivations-private \
  --left medha-answers.jsonl --left-model "$CHECKPOINT" --right claude-answers.jsonl --right-model "$CLAUDE_MODEL"
# A reviewer fills in the blinded judgment template before scoring.
python -m evals.research_comparison score --run derivations-private \
  --judgments finalized-judgments.jsonl --out reports/derivation-comparison
```

[Model operator and blind judging protocol](../evals/research_comparison/README.md)
