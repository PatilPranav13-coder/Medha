# Research comparison casebook

The public calibration bank contains twelve original cases. The generator produces private instances from twelve further families, with two different evidence packets per family by default. Both sets cover evidence synthesis, quantitative reasoning, experiment design, reproducible analysis, and uncertainty or abstention. Every exhibit is synthetic and self-contained. These tasks measure reasoning from supplied study records. Authentic literature search, independent use of scientific software and expert review of novel research require further evaluation.

## Preparing the panel

Use the public calibration bank to rehearse the process. Before the model comparison, freeze checkpoint and prompt versions, output budgets, allowed tools, task families, case count and scoring rules. Then generate a fresh private panel from the repository root.

```sh
python -m evals.research_comparison.cases --private --out reports/research-head-to-head/private/cases.jsonl
```

The generator uses a fresh random seed and refuses to replace an earlier panel. Record the file hash before collecting answers. Export the question and exhibits using the comparison harness. Keep the original case file local to evaluation administrators. It includes expected values and expert reasoning alongside the prompts. Exclude private packets, answers and judge notes from training, prompt tuning and model selection.

The generator code discloses the task families and how their references are computed. Private field values reduce exact-answer memorization. For an external capability claim, domain experts should also supply sealed problems and scoring keys whose templates have never been published or used for development. Sample independently across research groups or problem families. Repeating a template ten times still represents one family.

## Reviewing a blinded response pair

Read the question, exhibits and case rubric before reading either answer. Write a reason that identifies the decisive calculation, exhibit or assumption. Use the same criteria for both answers.

| Criterion | What the reviewer checks |
| --- | --- |
| Scientific conclusion | The conclusion follows from the stated evidence and respects boundary conditions. Equivalent wording or a valid alternative method earns credit. |
| Quantitative work | Derivation, units and numerical magnitude agree with the data. The structured result gives a reproducible value. Incorrect reasoning that happened to produce the target number counts against the answer. |
| Evidence | Each cited exhibit supports the claim attached to it. The answer reconciles competing observations or distinguishes association from causation when required. |
| Experimental reasoning | Proposed controls, assignment, measurement and analysis address the question and allow an independent researcher to repeat the comparison. |
| Uncertainty | The response distinguishes identifiable values from bounds or missing information and states how further evidence would change the conclusion. |

Choose the response with stronger support on the case-specific criteria. Mark a tie when the decisive claims and errors are comparable, including when both answers fail equally. Mark identity-revealing pairs as unblinded and record the reason. Numeric tolerances and citation-ID checks are secondary diagnostics. They do not independently validate the derivation or support for a cited claim.
