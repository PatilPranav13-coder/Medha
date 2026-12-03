# Chemistry papers and a blinded research comparison

Medha Chemistry v1 adds passages from 101 papers to the scientific pretraining corpus. The 97 arXiv papers come from the project's previously staged general science pool. They enter the curated scientific training stream for the first time in this release. Four additional journal articles were fetched from PMC Open Data. Each paper has at least one pair of distinct mathematical relations connected by an operation stated in the authors' prose. The gzip archive contains native pretraining JSONL with article-level credits on every record. [Release asset for repository collaborators](https://github.com/PatilPranav13-coder/Medha/releases) · [Previous scientific corpus](CHEMISTRY_RESEARCH.md)

| Split | Papers | Training-format records | Math spans | Relations | Marked transitions | Tokens with the 8,192-entry validation tokenizer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 88 | 181 | 5,108 | 1,789 | 193 | 322,813 |
| Validation | 13 | 22 | 483 | 163 | 20 | 33,819 |

Coverage centers on physical and theoretical chemistry, including electrolyte double layers, interfacial adsorption, polymer solutions, spectroscopy, and electronic structure. For example, a polymer study relates concentration and solvent quality to osmotic pressure, while a journal paper derives mixture adsorption enthalpies using classical density functional theory. [Polymer osmometry](https://arxiv.org/abs/2209.11546) · [Journal paper and DOI](https://pmc.ncbi.nlm.nih.gov/articles/PMC13034418/)

## Provenance and validation

The arXiv lock gives the pinned Common Pile revision, metadata snapshot, upstream shard hashes, article identifiers, original authors, licence, text hashes, and extracted passage digests. Both the converted text source and the local article-level metadata declared CC BY 4.0 on acquisition. Upstream replay verifies the full shard digest and the selected article's licence and text. Previously filtered Medha shards can also be replayed with per-article checks. The PMC extractor verifies the versioned metadata, retraction flag, article-level CC BY 4.0 permission, XML hash, and equations. Attribution in each record describes the edits. [Preprint lock](../datasets/chemistry_papers/arxiv.lock.json) · [Journal lock](../datasets/chemistry_papers/pmc.lock.json) · [Common Pile source](https://huggingface.co/datasets/common-pile/arxiv_papers) · [PMC Open Data](https://pmc.ncbi.nlm.nih.gov/tools/pmcaws/)

The extraction preserves supported mathematics in reading order. Headings, figures and unsupported formula blocks interrupt a candidate derivation. Equations sometimes refer to earlier definitions or later steps. A marked transition records what the author wrote. Mathematical validity, completeness and peer-review status require separate assessment. The sample favors papers with machine-readable formulas and explicit operations. It offers little coverage of synthetic or experimental organic chemistry.

The addition extends the 44-paper chemistry collection in PR #19. An article already assigned to validation there was excluded from this release. Each article belongs to one split. Source and text hashes, normalized titles where available in the combined source locks, available DOIs, and accessions were checked for repeats. The existing corpus builder rejected duplicate documents and checked copied passages across the new splits. Thirty-four preprint records lack a publisher DOI in the snapshot, so a journal version under another identifier can escape detection. The release passed the existing overlap check against 26 earlier public cases and the 30 new private cases. Earlier private panels were unavailable on this computer. The check uses exact normalized word spans and cannot detect all paraphrases or prior model exposure.

## Use the data

The collaborator draft release contains `medha-chemistry-v1.jsonl.gz`. The archive SHA-256 is `6d4ca825adf930c65c84cf0a52c18a20276b34f68c4ad3562d68ed4f8cd04685`. The decompressed JSONL SHA-256 is `b9fbebd1171e524063a8e779ac1acc4c3ab95a41db8b98d5bb3a5110347456ea`. Each row carries its train or validation assignment. To prepare streams with an existing Medha tokenizer, supply its original native tokenizer file. Repeat `--input` with other approved JSONL shards to prepare a combined corpus. The distributed trainer checks the corpus fingerprint on exact resume. An expanded corpus has a new fingerprint. [Training and checkpoint guide](FULL_PARAMETER_TRAINING.md)

```sh
echo '6d4ca825adf930c65c84cf0a52c18a20276b34f68c4ad3562d68ed4f8cd04685  medha-chemistry-v1.jsonl.gz' | sha256sum -c -
gzip -dc medha-chemistry-v1.jsonl.gz > chemistry.jsonl
python -m medha_local_llm.prepare_1b --input chemistry.jsonl \
  --tokenizer "$EXISTING_DATA/tokenizer.json" --vocab-size 32768 --out chemistry-streams
```

For validation here, a tokenizer learned on the chemistry training split had 8,192 entries. Freezing it and rebuilding the streams gave byte-identical results. Decoding the streams recovered every paper's ordered derivation digest. The counts above apply to that tokenizer. The 1T checkpoint's tokenizer was unavailable, so the release records can be encoded with that tokenizer when it is available.

## Rebuild the release and prepare the comparison

The default panel contains six fresh instances of each of five research problems. The generator uses a random seed on each invocation. Keep the frozen case file and coordinator directory private. Use only the matched requests to collect model outputs. The following commands create fresh directories in the checkout's ignored reports folder.

```sh
mkdir -p reports/chemistry-run
python -m evals.research_comparison.physical_chemistry --out reports/chemistry-run/cases.jsonl
python -m evals.research_comparison prepare --cases reports/chemistry-run/cases.jsonl \
  --out reports/chemistry-run/study --max-output-words 600 --max-output-tokens 1800

python -m scripts.prepare_chemistry_delta --pmc-cache reports/chemistry-run/pmc-cache \
  --holdout evals/research_comparison/chemistry_public.jsonl \
  --holdout evals/research_comparison/cases_public.jsonl \
  --holdout evals/research_comparison/disciplines_public.jsonl \
  --holdout evals/research_comparison/inverse_public.jsonl \
  --holdout evals/research_comparison/derivations_public.jsonl \
  --holdout reports/chemistry-run/cases.jsonl --out reports/chemistry-run/release
```

Online replay fetches the pinned public shards one at a time. For offline replay, supply `--offline --arxiv-shards "$MEDHA_DATA_ROOT/research-papers/arxiv-engineering"` and an existing PMC cache. Include additional private case banks with repeated `--holdout` arguments when the coordinator has them. Private material stays outside the training archive.

| Problem family | What the model has to do |
| --- | --- |
| Equilibrium thermodynamics | Infer reference enthalpy and heat-capacity change from equilibrium constants at three temperatures. Extrapolate and propose a test for curvature. |
| Binary vapour–liquid equilibrium | Derive activity coefficients, infer nonideality, locate the interior azeotrope, and predict a second vial's vapour composition. |
| Isotope spectroscopy | Separate harmonic and anharmonic terms from a shared detector offset. Explain the degeneracy in a single-isotope experiment. |
| Diffusion NMR | Invert a two-component echo series, order the physical roots, predict a fourth echo, and diagnose the ill-conditioned limit. |
| Polymer osmometry | Infer molar mass and a virial coefficient, propagate correlated measurement error, and decide whether a withheld reading fails the preregistered check. |

Each problem has three supplied exhibits and eight withheld operating points. Each model gets identical exhibits, one attempt, no tools, 600 words and 1,800 output tokens. The checker scores the predicted law, numeric results with units, and exhibit IDs. A blinded chemistry reviewer judges derivations, uncertainty and proposed experiments. Summarize outcomes by the five families because variants share a solution method. Generators and family descriptions are public, so these cases test fresh instances of known tasks.

All 30 reference laws passed their hidden predictions. Five deliberately misspecified laws, including ideal-solution and single-exponential approximations, failed on all 30 cases even with correct numeric result lines. This tests the scoring protocol. A Medha–Claude score requires independent responses from a specific checkpoint and a named Claude model. Use the existing native and provider collectors, then blind both answer files and grade the reviewer packet. [Collection and judging commands](DERIVATION_RESEARCH.md#test-scientific-reasoning-head-to-head)
