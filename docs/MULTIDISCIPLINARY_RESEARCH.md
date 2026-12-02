# Physics, chemistry, materials and engineering research release

The 2 December 2026 starter combines 138 newly selected papers with the prior 590 papers, 15 research-methods lessons and 88 original worked examples. Medha's native loader accepted **4,511,460 training tokens** across 2,625 records and **566,911 validation tokens** across 336 records. The archive is 4,418,413 bytes. The earlier release remains available separately. [Original release and provenance](SCIENCE_DATA_AND_COMPARISON.md)

| Added field | Coverage | Train papers | Validation papers | Train tokens | Validation tokens |
| --- | --- | ---: | ---: | ---: | ---: |
| Physics | Interferometers, cavities, diffraction gratings and optical readout | 28 | 4 | 89,507 | 15,508 |
| Chemistry | Dye adsorption, aqueous solubility, photocatalysis and solution calorimetry | 24 | 4 | 90,569 | 16,728 |
| Materials | Alloy microstructure, ceramic sintering, polymer heat transport and concrete | 37 | 5 | 199,184 | 36,645 |
| Engineering | Photovoltaic systems, heat exchangers, heat pumps, solar drying and bridge monitoring | 31 | 5 | 214,864 | 48,283 |

We searched Europe PMC for English open articles published during 2020–2024 in these subjects and reviewed the selection for topical fit. Each row in the lock identifies the versioned PMC accession, DOI, discipline, split and SHA-256 values for the archive metadata, full XML and extracted text. Replay checks the NLM open-access and retraction flags, the article type, XML identity, article-level CC BY 4.0 permission and author credits. The attribution travels with the token streams. The U.S. National Library of Medicine provided the article data through PubMed Central Open Data. This is a frozen snapshot. Check the current article record for corrections before relying on a finding. [Source lock](../datasets/multidisciplinary_papers/sources.lock.json) · [NLM dataset documentation](https://pmc.ncbi.nlm.nih.gov/tools/pmcaws/) · [NLM dataset terms](https://pmc-oa-opendata.s3.amazonaws.com/README.txt)

Whole papers stay in one split. The cumulative build checks duplicates and copied passages across splits. It learns a new 32,768-entry tokenizer from training records. The new source rows supply 594,124 training tokens. Relearning the vocabulary also changes the lengths of previously included papers. **Start a fresh training run for this archive.** A checkpoint from the earlier corpus carries a different tokenizer and dataset fingerprint.

The selection covers English-language author prose. Extraction omits figures, tables, displayed quotations and paragraphs containing equations, subscripts or superscripts. The collection remains concentrated in Earth science and has limited quantitative notation. Its size supports training-system trials. Production-scale pretraining and scientific capability evaluation remain separate work.

## Use on AWS or Yotta

Transfer the training archive and its receipt to a private shared volume. From a clean extraction directory on the cluster, verify the exact delivered bytes and set the training path.

```sh
echo 'e59606ddd32a14cbd46b2ed1180dcd71f84686c7693b07ef8ea298b3216b6425  medha-science-data.tar.gz' | sha256sum -c -
mkdir medha-science-v2
tar -xzf medha-science-data.tar.gz -C medha-science-v2
export CORPUS_DIR="$(realpath medha-science-v2/data)"
torchrun --standalone --nproc-per-node=2 -m medha_local_llm.check_training_cluster \
  --output-dir /private/shared/medha-probes
```

The two-GPU probe exercises the distributed runtime with a small fixture. For the full-size trial, use the fresh `CORPUS_DIR`, a fresh checkpoint directory, and the documented world size and memory checks. Local verification used the native archive loader and a tiny CPU checkpoint. The 1T configuration has completed zero optimizer steps. [Full-size training and restart commands](FULL_PARAMETER_TRAINING.md)

## Rebuild the archive

Retain the original paper and lesson directories prepared by the first release. Fetch the additional versioned XML and metadata once with the following command. To reproduce the selection from a populated cache, add `--offline` and choose a new output directory. Source drift fails the build and requires reviewing the revision.

```sh
python -m datasets.multidisciplinary_papers.prepare \
  --cache reports/pmc-cache --out reports/four-field-sources

python -m scripts.prepare_scientific_release \
  --source reports/paper-sources --source reports/method-sources --source reports/four-field-sources \
  --holdout evals/research_comparison/cases_public.jsonl \
  --holdout private-study/coordinator/cases.jsonl \
  --holdout evals/research_comparison/disciplines_public.jsonl \
  --holdout fields-private/coordinator/cases.jsonl --out reports/science-v2
```

The build checks the exact token streams against all audited source records. It screens both splits for known evaluation families and literal copied question, exhibit and answer passages. Paraphrases may survive screening. A rebuild on another OS can serialize manifest line endings differently. Use the supplied receipt for the delivered archive, and the receipt emitted by your build for that build.

## Compare a trained checkpoint with Claude

The coordinator kit holds four studies. Keep it on the evaluator's machine. Give each model operator only the study's `requests.jsonl`. The two new panels add **40 cases across 16 families**. The cumulative collection has 16 public and 60 private cases across 40 families. All 76 prompts fit the 4,096-token native context with the full 1,024-token output budget.

| Study directory | Cases | Use |
| --- | ---: | --- |
| `public-study` | 12 | General scientific calibration |
| `private-study` | 24 | Prior cross-disciplinary holdout |
| `fields-public` | 4 | One worked calibration case per new discipline |
| `fields-private` | 36 | Three private families per discipline, three distinct instances per family |

The new cases include inferring optical group delay, distinguishing field and intensity decay, identifying an underdetermined mixture, balancing phase mass, finding an error in an energy integral and designing a controlled field trial. Independent tests recalculate the numerical keys directly from the exhibits. Model operators get identical evidence, a single attempt, a 350-word limit and the same requested token budget. Capture the exact model identifiers and decoding settings. Score by discipline as well as by family. The 36 private instances represent 12 related families, so domain-level uncertainty remains large.

To generate a different private panel, run the following **before** training or prompt tuning. Audit the resulting case bank with the corpus builder. Keep the released private instances when comparing against the original frozen study.

```sh
python -m evals.research_comparison.disciplines --private --out reports/new-fields/cases.jsonl
python -m evals.research_comparison prepare --cases reports/new-fields/cases.jsonl --out reports/new-fields/study
```

Use `fields-private/requests.jsonl` with the checkpoint collector and the same file with the Claude collector or manual answer export. The blinded reviewer receives the anonymous review packet. The coordinator retains the answer key and produces the paired win/tie/loss report. The task families and synthetic exhibit generators are public. A broad scientific superiority claim requires independent expert-authored sealed tasks, judgments and results from the trained models. [Collection, blinding and scoring instructions](../evals/research_comparison/README.md)
