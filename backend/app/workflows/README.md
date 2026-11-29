# Bounded computational research

The authenticated `/lab` notebook creates a reproducible computational record from
an objective, user-authored hypothesis, protocol, variables and assumptions. It
runs four reviewed tools: CSV descriptive statistics, ordinary least squares,
an ideal Brayton cycle parameter sweep and an RK4 exponential-decay reference
experiment. No model, hosted API, generated code, shell, subprocess or live network
is used by these tools.

## Lifecycle

1. `POST /api/projects/{project_id}/runs` validates and freezes the input snapshot.
2. `POST /{run_id}/approve` takes the reviewed `input_hash`.
3. `POST /{run_id}/execute` atomically claims an approved record, computes,
   verifies and persists its result. Repeating this call after completion returns
   the same record without executing it again.
4. `POST /{run_id}/replay` creates a new pending record from the frozen inputs.
   It requires fresh approval, even when inputs are unchanged. Failed or interrupted
   runs are preserved; they are never silently overwritten.
5. `GET /{run_id}/report?format=markdown` (or `json`) exports the full private
   record, including data inputs, code hash, environment, events and result hash.
6. `GET /compare?left={run_id}&right={run_id}` compares completed runs of one tool.

A changed tool source hash invalidates execution approval; replay captures the new
implementation for review. The SHA-256 input hash covers the objective, hypothesis,
protocol, variables, assumptions, tool identity/version/source hash, inputs and
source snapshot. Result hashes exclude elapsed wall-clock time, making identical
calculations comparable. An uploaded CSV is copied into the experiment record, so
removing the document does not remove the experiment's reproducibility inputs.
Deleting the entire project deletes its runs through the database foreign key.

## Evidence boundaries

`pending_review` records are proposed work. A completed statistics or regression
run is `computed`; Brayton and ODE results are `simulated`. Numerical checks have
specific, reported meanings and do not certify a physical system. No record is
labelled as a physical experiment or as independently reviewed science.

CSV intervals use a 95% normal approximation to the sample-mean interval and are
only produced for 30 or more complete observations. They assume independence;
representativeness, distribution shape and causal meaning still need human review.
Regression reports association, fit and residual error, without claiming causation.
The Brayton tool assumes constant specific-heat ratio, ideal gas, isentropic
compression/expansion and no pressure losses. It does not calculate jet thrust or
check component temperature/material constraints. Its equation is documented in
[MIT Unified Engineering notes](https://web.mit.edu/16.unified/www/SPRING/propulsion/notes/node27.html),
with cycle context from [NASA Glenn](https://www.grc.nasa.gov/www/k-12/airplane/brayton.html). The ODE tool checks every RK4
step against the exact exponential solution, with tolerance 0.1% of initial value.

## Resource and security boundaries

Inputs reject unknown fields, nonfinite numbers, unknown tools and excessive
ranges. CSV is limited to 150,000 characters, 10,000 rows and 32 columns; sweeps to
200 points; ODE integration to 2,000 steps; projects to 200 saved runs. Every read,
mutation, dataset selection and export checks both project and user ownership.
Logs contain status events and timestamps, never dataset content or exception
strings. Source data intentionally exists in the owner-only input snapshot and
export. It is not used for training.

These fixed algorithms execute in the application thread pool. They are **not an
arbitrary-code sandbox**. Generated Python, dependency installation, external
scientific solvers and physical instruments remain separate integrations requiring
isolated workers and additional validation. No fallback attempts to run them here.
