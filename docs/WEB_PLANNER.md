# Native Medha web planner experiment

This is a CPU research model for extracting ten feature types from short English
web requests. It identifies accounts, storage, search, filters, dashboards,
projects, tasks, editing, responsive layout and APIs. The offline preview
shows an App Factory proposal. It cannot run generated code or approve a plan.
The default application and its inference routes are unchanged.

## What was trained

Start with the native two-layer coding pilot trained on 126 original arithmetic
examples for 1,800 steps. The local fine-tune reused an existing checkpoint with
SHA-256 `d07f627389c850e9cb1e2802cf90022e498db1fb24410a5414f0d63ab525f0b2`.
The Actions workflow rebuilds the parent from the same original fixtures.
Neither stage uses private conversations, external model responses or scraped data.

The training script adds 129 lexical embeddings initialized from the original
byte-pair embeddings. It updates all 72,480 parameters, including both attention
blocks. At each word the model selects one of eleven byte logits, including
an option for no feature. Its vocabulary comes only from the training set.
Unseen words cannot directly emit a feature. Scores below 0.8 are ignored.
These scores are uncalibrated. Requests over 96 words or 2,048 characters,
empty predictions and malformed checkpoints stop the preview.

After deduplication the training set contains 5,488 synthetic briefs containing combinations of
positive, optional and excluded requirements. Nine positive feature pairs are
reserved for development. Training uses 1,500 AdamW updates, batch size 32,
learning rate 0.002, seed 1907 and inverse square-root class weighting.
The report stores corpus, parent and final checkpoint hashes. The specialized
format is separate from chat checkpoints. It has no measured language
generation or general programming ability.

## Local measurements on 12 December 2026

Each case requires the entire predicted feature set to match. A missing or
additional feature fails the case. The literal control matches any complete
phrase from the training vocabulary. It has no negation handling.

| Panel | Literal control | Trained decoder |
| --- | ---: | ---: |
| Development, 9 reserved pairs in recombined wording | 104/104 | 104/104 |
| Separate transfer panel with paraphrases, exclusions and ambiguous text | 8/30 | 15/30 |

The unadapted decoder with the new input vocabulary and label mapping scored
0/104 on development. Early experiments overpredicted features or stopped
after two. The final training data varies count, order and excluded features.
The development set and two project briefs guided iteration. The transfer
panel was written after the final training recipe was fixed. It includes
paraphrases whose vocabulary the model cannot recognize. Negation across
clauses is unreliable. Treat this small panel as a diagnostic. Future training
needs fresh held-out cases.

The tourism and task-management briefs each used 17 word tokens. Both
produced the expected features. The adapter selected four tasks for tourism
and five for task management, including SQLite storage for the latter.
The adapter supplies the architecture, permitted task definitions and checks.
The actual Factory scheduler persisted each plan and stopped at owner approval.
No specialist, sandbox or application was executed by these two tests.
End-to-end live generation and the WP3 release gate remain open.

## Reproduce locally

Use the existing backend development dependencies and CPU PyTorch version
from the [training workflow](../.github/workflows/web-planner.yml).
Run from the repository root with a new output directory.

```sh
export MEDHA_WEB_PLANNER_DIR=reports/web-planner
python -m medha_local_llm.train_web_requirements --out "$MEDHA_WEB_PLANNER_DIR"
python -m unittest medha_local_llm.tests.test_web_requirements
python -m pytest backend/tests/test_factory_web_proposal.py backend/tests/native_web_acceptance.py -q
```

To reuse a trusted coding pilot, add `--base /path/to/coding-pilot.pt` during
training. To preview an existing build, use the four files in the
`medha-web-planner-cpu` artifact from a trusted main run. Compare the checkpoint
hash to the SHA-256 printed in that run's training log. Set `PLANNER_SHA256`
to that value. From the root, with the artifact extracted under
`reports/web-planner`, run the following.

```sh
printf '%s\n' 'A searchable dashboard with project management and editing' |
  PYTHONPATH=backend:. python -m app.factory.web_proposal \
    --checkpoint reports/web-planner/web-requirements.pt --sha256 "$PLANNER_SHA256"
```

Only load operator-reviewed checkpoints. The preview uses bounded input,
hash verification and tensor-only loading. It does not echo the brief.
`report.json` contains individual predictions indexed by case hash.
`tourism.json` and `tasks.json` record the approval boundary.
No weights enter Git or the production image.

## Continuing training with a third Transformer block

The [context experiment](WEB_PLANNER_CONTEXT.md) fine-tunes the v1 checkpoint
with a learned character network and a bidirectional final block. It compares
two attention modes with identical training batches and keeps both checkpoints
in a separate Actions artifact.
