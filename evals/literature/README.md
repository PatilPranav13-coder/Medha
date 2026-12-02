# Literature evidence demonstration

Can a researcher trace Medha's evidence back to the right paper, and does the cited passage contain the fact the question asks for? This offline demonstration sends seven questions through the workspace's ordinary document upload, report, citation and Markdown export routes. It uses two short published excerpts about gravitational-wave observations, five answerable questions and two questions whose answers are absent from the excerpts.

## Reproduce the run

From the repository root, install the existing backend development requirements. Run the benchmark in a fresh Python process.

```sh
python -m pip install -r backend/requirements-dev.txt
python -m evals.literature --output literature-evidence.json --review-sheet literature-review.csv
```

The command creates a disposable SQLite project and private document store, registers a local test account, and uploads the two checked-in excerpts. It reads each saved report, fetches each citation through its authenticated route and checks that the Markdown export identifies the saved report. The score packet uses stable paper identifiers. It excludes transient project IDs and timestamps. The gold answers and required spans stay with the scorer. The application receives only the question text when generating a report. No model, embedding service or publisher download is needed during the run.

## Measured results

| Measure | Result | What was checked |
|---|---:|---|
| Citation integrity | 10/10 | Citation resolved to the expected document, chunk, page and text. The source DOI, source digest, passage digest and original excerpt matched. |
| Support precision | 6/10 | Returned citations that contained the annotated span from the correct paper, across all seven questions |
| Reference evidence recall | 6/6 | Annotated source-and-span pairs found across the five answerable questions |
| First citation supports a single-source question | 4/4 | Correct supporting passage ranked first when exactly one paper was expected |
| Abstention on unsupported questions | 1/2 | Report returned zero citations and recorded insufficient evidence |

For the question about signal-to-noise ratios, Medha retrieved the source for the September observation's matched-filter ratio of **24** and the source for the December observation's offline network ratio of **13**. This checks retrieval of the reported values. The workspace emits excerpts for inspection.

On the baseline at `7c670fd`, a question about calibration-buffer pH returned two astronomy citations. Ignoring a few common English grammatical words removed both false matches. Support precision rose from 6/12 to 6/10, with all six expected spans still found. The mirror-coating question still retrieves the GW151226 excerpt because the event name matches. That excerpt gives no coating thickness. The scorer records the missing support even though the citation resolves.

## Independent review

The workspace CI run attaches the JSON packet and CSV as `literature-evidence-review`. Review the CSV first. For each citation, open the DOI, compare the returned passage with the published abstract and judge whether it answers the question. Suggested judgments are `supports`, `partial`, `background_only` and `unrelated`. For an empty result, use `appropriate_abstention` or `missed_evidence`. Add a reviewer identifier and reasoning in the notes. Then compare with the reference answers in the JSON and identify disagreements. Human judgments are blank until a reviewer records them.

This is a public regression fixture. The two excerpts each fit in one passage, and retrieval can return both. Recall here says little about finding evidence in a large library. Exact-span support does not establish scientific entailment, independent peer review or the correctness of a generated answer. Keep the fixture outside training exports and use separate blinded cases for model evaluation.

## Sources and reuse

B. P. Abbott et al. (LIGO Scientific Collaboration and Virgo Collaboration), “Observation of Gravitational Waves from a Binary Black Hole Merger,” *Physical Review Letters* 116, 061102 (2016). [Published paper](https://doi.org/10.1103/PhysRevLett.116.061102) · [Publisher-deposited metadata and licence](https://api.crossref.org/works/10.1103/PhysRevLett.116.061102)

B. P. Abbott et al. (LIGO Scientific Collaboration and Virgo Collaboration), “GW151226: Observation of Gravitational Waves from a 22-Solar-Mass Binary Black Hole Coalescence,” *Physical Review Letters* 116, 241103 (2016). [Published paper](https://doi.org/10.1103/PhysRevLett.116.241103) · [Publisher-deposited metadata and licence](https://api.crossref.org/works/10.1103/PhysRevLett.116.241103)

The publisher's Crossref records identify CC BY 3.0 for both versions of record. The two text fixtures reproduce selected abstract passages with whitespace normalized and omissions marked `[…]`. Attribution and hashes are recorded in `sources.json`. The questions and reference annotations were prepared for this demonstration and await independent review. [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
