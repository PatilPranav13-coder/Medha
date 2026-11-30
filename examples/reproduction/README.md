# Synthetic paper reproduction walkthrough

These two input files are authored software examples. They contain no published
research result or private measurements. A successful run measures the selected
model and workflow on this narrow task only.

1. Configure a permitted model profile, explicit spending allowances, the agent
   worker and the Docker-only sandbox worker using
   [the operating guide](../../docs/REPRODUCTION_WORKFLOW.md#operator-setup).
2. Sign in, create a project and open `/reproduce`.
3. Upload `paper.txt` as the paper and `observations.csv` as the dataset.
4. Select the stored passage containing this exact quotation:
   `The fitted slope is 2 metres per second.`
5. Choose **Ordinary least squares**, predictor `time`, response `distance`,
   predictor unit `s`, response unit `m`, target metric `slope`, target value `2`,
   absolute tolerance `0.000001`. Explicitly select the configured model profile
   and review the displayed run budgets.
6. Ask: `Recompute the reported slope from the supplied observations and explain
   the assumptions and unresolved scientific questions.`
7. Start, inspect the proposed plan and mandatory checks, then approve the plan.
   Review each proposed write or execution action. Uploaded content is tainted,
   so general preapproval does not remove these exact-action reviews.
8. Watch progress. Once every required current check passes, publish the result.
   Inspect the scatter/fit plot, residuals and table; download the report and ZIP;
   open the imported analysis source in Studio.

The analytically expected slope is 2 and intercept is 1. The worker must actually
run model-written code and three fixed tests, independently recompute metrics,
check declared units and resolve the exact quotation before publication. A model
claim or a zero exit code alone cannot establish a passing result.

To exercise discrepancy reporting, create a separate run with an owner-declared
target of 2.1. Correct computation should report a difference while retaining
passing computation checks. The software must not force the result to match.

The exported `web/index.html` is a self-contained interactive viewer authored by
the application. Browser interaction is separately marked unverified. The
analysis program's test evidence belongs to its original source revision;
editing or restoring files in Studio requires fresh execution to claim new test
results. This release does not automatically rerun an edited Studio revision.
