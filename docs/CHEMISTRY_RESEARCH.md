# Chemistry training papers and blinded mechanism tests

This release extends the 1,161-paper scientific corpus with a physical and quantitative chemistry collection. Each new paper contributes at least one author-written passage that connects two distinct mathematical relations. The source lock records the title, DOI, PMC revision, split, equation and passage counts, and source hashes. Replaying it verifies the titles as well as counts, licences, author credits and text hashes. [Chemistry paper catalogue and pins](../datasets/multidisciplinary_papers/chemistry.lock.json)

## Which papers enter training

The release adds **44 chemistry papers**, taking the cumulative archive to **1,205 research papers**, alongside 15 methods lessons and 88 worked examples. Across the four collections that assign chemistry explicitly, the labelled count rises from 71 to 115. After screening 1,544 candidate records across two searches, 62 met the first technical selection. Title review retained 44 relevant papers and removed off-topic matches. The counts below refer only to the additions.

| New chemistry material | Training | Validation | Total |
| --- | ---: | ---: | ---: |
| Papers | 38 | 6 | 44 |
| Explicit derivation passages | 69 | 10 | 79 |
| Relations in retained math | 1,645 | 305 | 1,950 |
| All retained math spans | 3,468 | 611 | 4,079 |

Across all collections, the packaged training split has **9,669,893 tokens in 5,036 records** and validation has **1,253,027 tokens in 657 records**. The archive is 8,467,633 bytes. It fits a corpus-ingestion or training pilot. It is far smaller than the data needed to pretrain a competitive dense trillion-parameter model.

The search covered solution and interfacial thermodynamics, spectroscopy, molecular electronic structure, reaction kinetics, transport and chemical separations. Candidate records came from Europe PMC. The build uses versioned PMC Open Data XML and metadata from the US National Library of Medicine. Eligibility requires matching DOI and revision, an English research article, article-level CC BY 4.0 terms, and named authors. The pinned metadata must identify an open-access, unretracted publisher article. A source's status can change after the pinned revision. [PMC Open Data](https://pmc.ncbi.nlm.nih.gov/tools/pmcaws/)

The extractor keeps supported MathML together with source prose linking successive equations by a mathematical operation. It omits unsupported formula paragraphs and breaks at figures or section boundaries. The split preserves existing papers' assignments and checks new text for exact document duplicates and cross-split passage overlap. The package also checks held-out case text for literal overlap. Neither check establishes chemical novelty or catches every paraphrase. A marked passage can depend on definitions elsewhere in the paper. The counts measure preserved text, not proof correctness. [Extraction method](DERIVATION_RESEARCH.md)

Examples from the retained texts include substituting observed quantities into a calorimetric heat expression, recasting diffusion-coupled rate equations in dimensionless form, and substituting a relation into a solvation free-energy integral. Selection is strongest in physical and theoretical chemistry. [Micellization calorimetry](https://pmc.ncbi.nlm.nih.gov/articles/PMC7922405/) · [Diffusion and kinetic model discrimination](https://pmc.ncbi.nlm.nih.gov/articles/PMC13206072/) · [Solvation free energies](https://pmc.ncbi.nlm.nih.gov/articles/PMC13374039/)

## Run the chemistry comparison

The cumulative kit contains 216 cases across 76 families, with 26 public calibration cases and 190 private cases. The added chemistry tasks use synthetic measurements. A new family should receive independent review before its outcomes support a capability claim.

An independent calculation on the frozen cases reproduced all 94 numeric answer keys to within one tenth of their grading tolerance. The reference laws passed at 256 hidden settings. A fixed answer of A earns 9 of 30 private control decisions. These checks measure the benchmark itself. Model answers and blinded scientific judgments are still outstanding.

The new panel has **30 private instances from six problem families** and two separate public calibration cases. Each requires a general equation, calibrated numerical predictions with units, an interpretation of an independent measurement and a follow-up experiment. In the private panel, 18 controls distinguish a single candidate, six are compatible with both, and six reject both under the stated two-standard-uncertainty rule. That rule is a fixed grading convention for synthetic scalar measurements with precise calibrations.

| Private family | What the comparison tests |
| --- | --- |
| Fluorescence quenching | An intensity series fixes the unordered static and dynamic constants. A lifetime measurement can distinguish their assignments. |
| Two-phase dye partition | Dimerization and a nonlinear detector give the same optical calibration. An independent species fraction tests the competing explanations. |
| Charged gel in salt | Internal ion readings constrain charge and partition. Titration after a salt change tests fixed charge against salt-dependent charge. |
| Consecutive reactions | Early product derivatives determine two rates. The terminal curve cannot order them, but an intermediate measurement can. |
| Binary vapor–liquid equilibrium | Derive activities from excess Gibbs energy. Test a competing instrument response that agrees at the pure endpoints and midpoint. |
| Chromatographic band broadening | Two column lengths separate dispersion from external broadening. A bypass control tests constant spatial against constant temporal variance. |

Both participants receive identical exhibits, one attempt, up to 650 words and 1,900 output tokens on the new panel. The scorer checks the proposed law at eight hidden settings. It also checks numerical values, units, exhibit IDs and the final four-way control decision. In `report.json`, `control_decisions_expected_by_reported` tabulates the reported choices by correct outcome for each model, including missing and invalid decisions. A blinded reviewer judges derivation quality, assumptions and proposed follow-ups. The six families and their generators are public. Exact private instances stay with the coordinator. Five variants per family test repeatability; use independently authored families to assess broader research capability.

Unzip the coordinator archive on the evaluator machine. Give each model operator only `chemistry-private/requests.jsonl`. Record the exact native checkpoint, Claude model ID, decoding settings and failures. The optional API collection command requires an authorized account and may incur charges. The historical panels retain their original budgets.

```sh
torchrun --nnodes="$NNODES" --nproc-per-node="$GPUS_PER_NODE" \
  --rdzv-backend=c10d --rdzv-endpoint="$MASTER_ADDR:$MASTER_PORT" --rdzv-id="$JOB_ID" \
  -m evals.research_comparison.native_collect --requests chemistry-private/requests.jsonl \
  --checkpoint "$CHECKPOINT" --data "$CORPUS_DIR" --out medha-chemistry.jsonl
python -m evals.research_comparison.collect --provider anthropic --model "$CLAUDE_MODEL" \
  --requests chemistry-private/requests.jsonl --out claude-chemistry.jsonl
python -m evals.research_comparison blind --run chemistry-private \
  --left medha-chemistry.jsonl --left-model "$CHECKPOINT" \
  --right claude-chemistry.jsonl --right-model "$CLAUDE_MODEL"
# An independent reviewer completes the shuffled judgment template.
python -m evals.research_comparison score --run chemistry-private \
  --judgments finalized-judgments.jsonl --out reports/chemistry-comparison
```

## Rebuild or use the training data

To reconstruct the collection, prepare the five source directories from the previous release and unpack the ten-panel evaluation kit in a private directory. The private case files are used to check for leakage and stay out of the corpus. Add `--offline` when replaying a populated article cache. [Earlier sources and rebuild commands](DERIVATION_RESEARCH.md)

```sh
python -m datasets.multidisciplinary_papers.prepare \
  --lock datasets/multidisciplinary_papers/chemistry.lock.json \
  --cache reports/chemistry-xml --out reports/chemistry-papers
python -m scripts.prepare_scientific_release \
  --source reports/paper-sources --source reports/method-sources --source reports/four-field-sources \
  --source reports/equation-papers --source reports/derivation-papers --source reports/chemistry-papers \
  --holdout public-study/coordinator/cases.jsonl --holdout private-study/coordinator/cases.jsonl \
  --holdout fields-public/coordinator/cases.jsonl --holdout fields-private/coordinator/cases.jsonl \
  --holdout inverse-public/coordinator/cases.jsonl --holdout inverse-private/coordinator/cases.jsonl \
  --holdout derivations-public/coordinator/cases.jsonl --holdout derivations-private/coordinator/cases.jsonl \
  --holdout chemistry-public/coordinator/cases.jsonl --holdout chemistry-private/coordinator/cases.jsonl \
  --out reports/science-chemistry
```

For AWS or Yotta, transfer the training archive and its receipt to a private shared volume. Verify the archive checksum before extraction. Check the output against the trained-on tokenizer and article digests below, then run the two-GPU probe on an existing allocation. Use a fresh checkpoint directory and the tokenizer delivered with this release. [Full-size training commands and capacity assumptions](FULL_PARAMETER_TRAINING.md)

```sh
echo '236a1016872888cd75b7dbcfc36392be4ee5a87a5a97e81a948b8696c6c66952  medha-science-data.tar.gz' | sha256sum -c -
mkdir medha-chemistry
tar -xzf medha-science-data.tar.gz -C medha-chemistry
python -m scripts.verify_equation_streams --root medha-chemistry
export CORPUS_DIR="$(realpath medha-chemistry/data)"
torchrun --standalone --nproc-per-node=2 -m medha_local_llm.check_training_cluster \
  --output-dir /private/shared/medha-probes
```
