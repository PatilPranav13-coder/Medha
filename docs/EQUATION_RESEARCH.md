# Equation-bearing papers and inverse-problem comparisons

The cumulative training release contains **953 research papers**, 15 research-methods lessons and 88 original worked examples. It has **6,597,972 training tokens** in 3,643 records and **858,535 validation tokens** in 477 records. The new collection adds 225 papers whose retained text contains mathematical relations in at least two separate passages. The previous cumulative release contained 728 papers. [Previous release](MULTIDISCIPLINARY_RESEARCH.md)

| New topic | Training papers | Validation papers | Training relations | Validation relations |
| --- | ---: | ---: | ---: | ---: |
| Physics, including optical cavities, diffraction and interferometry | 72 | 10 | 1,344 | 119 |
| Chemistry, including solution equilibria, conductivity and adsorption models | 30 | 4 | 212 | 27 |
| Materials, including thermal transport, alloys and structural materials | 47 | 7 | 377 | 32 |
| Engineering, including photovoltaics, heat pumps and heat exchangers | 48 | 7 | 1,035 | 80 |
| **Total** | **197** | **28** | **2,968** | **258** |

There are **3,226 occurrences of expressions containing relational signs**, including equalities, approximations and inequalities. The archive contains **7,834 mathematical spans** when isolated symbols, units and other expressions are included. These are occurrence counts. The same physical law can occur in several independent papers.

## What the equations preserve

U.S. National Library of Medicine PMC Open Data supplied the versioned article XML and metadata. Each addition has a matched DOI and archive revision, a CC BY 4.0 article licence, author credits and no retraction flag in the pinned metadata. Future corrections may change the record. The public lock includes the field, split, source hashes, extracted-text hash and mathematical counts for each paper. [Paper source lock](../datasets/multidisciplinary_papers/equations.lock.json) · [NLM archive documentation](https://pmc.ncbi.nlm.nih.gov/tools/pmcaws/) · [Dataset terms](https://pmc-oa-opendata.s3.amazonaws.com/README.txt)

The importer reads the publisher's Presentation MathML in article order. Roots, fractions, super- and subscripts, fenced expressions, limits and supported rectangular matrices retain their structure. For example, a fraction with numerator √a and denominator b² becomes `⟦MATH \frac{\sqrt{a}}{{b}^{2}} MATH⟧`. Medha reads the notation as inert text. A JATS alternatives group contributes its primary supported mathematical representation once. Unsupported formula paragraphs, image-only mathematics, quoted blocks, figures and tables are omitted. This creates selection bias toward publishers with machine-readable mathematics. [JATS formula structure](https://jats.nlm.nih.gov/publishing/tag-library/1.4/element/disp-formula.html)

The packer keeps each bounded mathematical span in one training record. Data checks cover article identity, rights, copied passages, repeated DOIs and leakage into the public and private evaluations. Each paper belongs to one split. The archive verifier decodes the trainer's actual token files, checks document boundaries and reports an ordered SHA-256 for the mathematical spans in each split. The release check compares those hashes against the extracted sources. Literal matching can miss paraphrases.

## Use on AWS or Yotta

Both decoded splits reproduced the ordered mathematical text hashes of the approved source records. A 1,079,456-parameter CPU model completed an optimizer step on the delivered archive, saved a checkpoint, restored it in a fresh process and completed step two.

Verify the archive on a private shared volume before extracting it. The exact delivered archive is 6,179,124 bytes. The two-GPU probe exercises the trainer, interconnect and checkpoint path on an existing allocation.

```sh
echo '2988a86cc551ee1f96c806a175d6f1ef1da80002f7515fc36c13e5be6c4e750a  medha-science-data.tar.gz' | sha256sum -c -
mkdir medha-science-equations
tar -xzf medha-science-data.tar.gz -C medha-science-equations
python -m scripts.verify_equation_streams --root medha-science-equations
export CORPUS_DIR="$(realpath medha-science-equations/data)"
torchrun --standalone --nproc-per-node=2 -m medha_local_llm.check_training_cluster \
  --output-dir /private/shared/medha-probes
```

Start a fresh full-size run with a fresh checkpoint directory. This release learned a 32,768-entry tokenizer on its own training split and has a new corpus fingerprint. The archive supports training and recovery trials. A competitive trillion-parameter model requires a much larger and more diverse corpus. Full-size GPU training and scientific performance remain unmeasured. [1T capacity requirements and training commands](FULL_PARAMETER_TRAINING.md)

## Rebuild the release

Prepare the three earlier source directories using the previous guide. Fetch the additional pins from NLM once, or supply a pre-populated cache and add `--offline`. A changed source fails verification. Keep the reference case files on the coordinator machine. The packaged corpus contains none of the private instances.

```sh
python -m datasets.multidisciplinary_papers.prepare \
  --lock datasets/multidisciplinary_papers/equations.lock.json \
  --cache reports/equation-xml --out reports/equation-papers
python -m scripts.prepare_scientific_release \
  --source reports/paper-sources --source reports/method-sources \
  --source reports/four-field-sources --source reports/equation-papers \
  --holdout evals/research_comparison/cases_public.jsonl \
  --holdout private-study/coordinator/cases.jsonl \
  --holdout evals/research_comparison/disciplines_public.jsonl \
  --holdout fields-private/coordinator/cases.jsonl \
  --holdout evals/research_comparison/inverse_public.jsonl \
  --holdout inverse-private/coordinator/cases.jsonl --out reports/science-equations
```

## Harder head-to-head tests

All 64 new cases passed an offline packaging check using fabricated answers through the matched requests, blinded review, unit and citation checks, and four-field score reports. The longest new private prompt uses 485 native tokens. It fits the 4,096-token context with the full 1,536-token response budget. No Claude or full-size Medha answers were collected.

The new studies add four public calibration cases and **60 private instances in 12 distinct families**. Each field contributes three private families, with five variants per family. The cumulative kit has 20 public and 120 private cases across 56 families. Numerical checks require two or three correctly ordered results with units and case-specific tolerances. A blinded reviewer scores the derivation, response to contradictory evidence, and whether the requested inference is identifiable.

| Field | Example of the reasoning required |
| --- | --- |
| Physics | Recover two exponential decay factors from four readings, predict an unused fifth reading and identify when recovery becomes unstable. |
| Chemistry | Infer both rates in reversible dye kinetics by using calibration and the ratio of successive signal increments. Check an unused reading. |
| Materials | Infer the unordered conductivities of two constituents from series and parallel measurements. Use a second laminate to resolve the label ambiguity. |
| Engineering | Infer two thermal conductances and one capacity from the initial slope, curvature and final temperature. Identify the hidden capacity that remains unconstrained. |

Each new request gives both models identical evidence, one attempt, up to 500 words and 1,536 output tokens. Earlier panels retain their published budgets. Keep each panel's results separate. Share only the relevant `requests.jsonl` with each model operator. The generators are public and the exhibits synthetic. To evaluate performance beyond these families, obtain independent expert-authored cases and blind judgments.

With both the trained checkpoint and the six study directories available, collect answers on the same frozen private panel. Record the exact checkpoint, Claude model identifier and decoding settings. The optional Claude API collector requires an authorized account and may incur charges. An exported answer file also works.

```sh
torchrun --nnodes="$NNODES" --nproc-per-node="$GPUS_PER_NODE" \
  --rdzv-backend=c10d --rdzv-endpoint="$MASTER_ADDR:$MASTER_PORT" --rdzv-id="$JOB_ID" \
  -m evals.research_comparison.native_collect --requests inverse-private/requests.jsonl \
  --checkpoint "$CHECKPOINT" --data "$CORPUS_DIR" --out medha-answers.jsonl
python -m evals.research_comparison.collect --provider anthropic --model "$CLAUDE_MODEL" \
  --requests inverse-private/requests.jsonl --out claude-answers.jsonl
python -m evals.research_comparison blind --run inverse-private \
  --left medha-answers.jsonl --left-model "$CHECKPOINT" --right claude-answers.jsonl --right-model "$CLAUDE_MODEL"
python -m evals.research_comparison score --run inverse-private --judgments finalized-judgments.jsonl \
  --out reports/inverse-comparison
```

For a separately frozen private panel, generate its private case bank before training or tuning. Prepare it with the same budget and add the case bank to the release's leakage checks. [Judging procedure and interpretation of family-level intervals](../evals/research_comparison/README.md)

```sh
python -m evals.research_comparison.inverse_problems --private --out reports/new-inverse/cases.jsonl
python -m evals.research_comparison prepare --cases reports/new-inverse/cases.jsonl \
  --max-output-words 500 --max-output-tokens 1536 --out reports/new-inverse/study
```
