# Scientific research head-to-head

The chemistry panel adds six private families with independent control measurements and a four-way decision. Its report counts unresolved, falsified, missing and invalid decisions alongside quantitative checks. [Chemistry release and scoring guide](../../docs/CHEMISTRY_RESEARCH.md)

The four-field extension adds 40 cases for physics, chemistry, materials and engineering. Each discipline has one public calibration case and nine private instances from three additional families. The sealed release uses the same collection, blinding and scoring commands below. See the [expanded corpus and evaluation guide](../../docs/MULTIDISCIPLINARY_RESEARCH.md).

The primary outcome is the blind reviewer’s preference on paired answers. Each participant receives the same question, evidence, citation instructions and output budget. Reviewers assess the method and its scientific limits against a case-specific reference and rubric. Numeric and citation checks provide separate diagnostics.

## Prepare

Run the public cases first to check the operators’ workflow. Create a study directory outside Git. The examples use the ignored `reports/` directory.

```sh
python -m evals.research_comparison prepare --cases evals/research_comparison/cases_public.jsonl --out reports/public-research-run
```

For a held-out run, commission independent cases from domain reviewers or start with locally generated variants. The generator varies inputs within authored problem families. A reviewer should audit each case, correct ambiguous questions, and add novel source packets and methods before making a capability comparison. Keep case files and answers outside training, instruction tuning, retrieval indexes and prompt development.

```sh
python -m evals.research_comparison.cases --private --out reports/private-cases.jsonl
python -m evals.research_comparison prepare --cases reports/private-cases.jsonl --out reports/research-run
```

Hash and freeze the bank before either model answers. Record evaluation date, exact Medha checkpoint plus serving version, exact Claude model version, inference settings, time limits and enabled tools. Predeclare which reviewers will judge the answers and how you will handle ties. This protocol uses one attempt per case, independent sessions, no external tools, identical supplied exhibits, and the same requested output-token and word limits. Provider tokenizers may differ. The default common word cap is 350 whitespace-separated words and the requested native output cap is 1,024 tokens. Those flags can be set at preparation time.

## Collect and blind

Give the model operator only `requests.jsonl` and a copy of `answers.template.jsonl`. Protect `coordinator/`, references and answer sheets from participants. For a manual or existing third-party run, keep each request ID and digest, write the raw answer into `answer`, and record provider-reported output tokens in `output_tokens` when available. On a failed attempt, leave `answer` empty and enter a short code in `error`. Preserve refusals and uncertainty statements as the answers given. Do not retry selectively, edit model wording or fill in missing answers.

The optional collector supports configured inference endpoints. Use an already authorized endpoint and its exact model ID. The offline harness can run entirely from independent exported answers. The collector and blinding operator should not adjudicate the study.

```sh
python -m evals.research_comparison blind --run reports/research-run --left reports/medha-answers.jsonl --right reports/claude-answers.jsonl --left-model "Medha checkpoint SHA256 and revision" --right-model "exact dated Claude model ID"
```

Share only `pairing/reviewer/` with the independent judge. It contains evidence, the expert reference, the rubric and anonymous responses. The coordinator retains the random per-case A/B mapping. Position is balanced across reviewable pairs. Unknown IDs, repeated records or responses attached to a different request digest fail verification.

## Judge and score

Copy `judgments.template.jsonl` to a fresh file. For each `pair_id`, enter `A`, `B` or `tie` in `winner` and explain that choice in `reason`. If the wording reveals a participant’s identity, enter `unblinded` with the reason. Leave unresolved cases blank. This implementation scores one finalized judgment per pair. Use a predeclared consensus procedure if multiple experts review the same case.

```sh
python -m evals.research_comparison score --run reports/research-run --judgments reports/final-judgments.jsonl --out reports/research-results
```

The Markdown and JSON reports show case wins, ties and losses, per-category outcomes, missing responses, generation failures, budget overruns and the number of supplied provider token counts. Common word limits are enforced during import. Native token limits are checked when provider counts are present. Missing provider counts limit what can be verified about generation.

Every attempted case counts toward coverage. Family-level inference requires two valid answers and a blinded judgment on every case. A family contributes one left win, right win or tie according to the majority of its case preferences. A Wilson 95% interval summarizes the left participant’s win share **among decisive families**. The denominator excludes tied families, whose number is reported separately. Interpreting this interval beyond the bank requires independently sampled families. Public examples and variants from one author have limited domain coverage.

The programmatic quantity check tests the requested final `RESULT` lines, units and case-specific absolute tolerances. The exhibit check verifies required exhibit IDs and detects cited IDs outside the supplied packet. Only expert review evaluates whether an exhibit actually supports the conclusion. Store reviewer notes and protocol decisions with the report. A result describes those named model versions on that frozen workload.
