# Native coding generalization pilot

Train and evaluate a research checkpoint for complete Python functions. The model learns three original task families: affine transforms, clamping, and floor division after an offset. The earlier arithmetic tasks are retained as a regression panel. All prompts are generated in the repository. The run uses no external model outputs or user chats.

Each family has separate training, validation, and test parameter pairs. The same pair stays in the same split across prompt variants. Longer test prompts use wording held out from training. The tokenizer sees training prompts and reference answers only. The optimizer sees assistant answer tokens only. Checkpoint selection uses validation loss, and the emitted checkpoint is reloaded for the test score.

Each generated function must have the requested signature and agree with an independent reference on 51 numerical inputs, including negative and out-of-range values. A bounded AST checker scores the return expression without running the generated source.

The raw decoder emits both the expression and its numeric literals. The number-binding variant receives a prompt with one or two integer literals replaced by named slots. Its model generates an expression, then a deterministic AST pass restores those exact literals. The adapter preserves the operations the model generated. The report retains the raw model output beside the bound function. This variant tests operation selection and code composition when the values are supplied explicitly.

## Reproduce

Use the [GitHub Actions workflow](../.github/workflows/native-coding-generalization.yml) or run the following with the repository's PyTorch dependencies. An optional `--baseline-checkpoint` evaluates the earlier varied-prompt checkpoint on the same held-out tasks.

```sh
python -m medha_local_llm.coding_generalization \
  --out /tmp/medha-coding-generalization --steps 2200 --threads 2
```

For the strongest tested variant, add `--number-binding --mixed-wording` and select a fresh output directory. Mixed wording varies where the request for code appears and adds longer technical descriptions in the training split. A separate set of challenge prompts stays out of both training and validation.

The output contains the checkpoint, reproducible fixtures, and a report with dataset and checkpoint hashes, held-out loss, per-task outputs and scores. GitHub Actions reproduces the earlier pilot, trains both variants, and runs the exploratory 210-task capability bank against the raw decoder. The artifact includes both checkpoints and their reports.

## Measured results

The mixed-wording checkpoint has 353,952 parameters. Its CPU run used 3,294 training examples, 40 validation prompts and 2,200 optimizer steps, including repeated prompts for each training instance. Validation selected step 400, where answer-token loss was 0.0061, down from 6.1943 before training. The reloaded checkpoint had SHA-256 `e80387a122a76497dc62c3df514d2411a02997b6d6d2efef344a41a3d35f5971`.

| Held-out cases | Prior trained pilot | Raw decoder | Number binding | Number binding with mixed wording |
| --- | ---: | ---: | ---: | ---: |
| Short composed tasks | 2/40 | 0/40 | 40/40 | 40/40 |
| Longer descriptions | 0/40 | 0/40 | 0/40 | 40/40 |
| Fresh challenge wording | 0/40 | Unmeasured | Unmeasured | 26/40 |
| Prior arithmetic prompts | 6/6 | 0/6 | 6/6 | 2/6 |
| Prior arithmetic paraphrases | 1/6 | 0/6 | 2/6 | 0/6 |

The 132-case panel includes multiple phrasings of the same underlying task pairs. The mixed-wording run passed 108 cases. Its changes improved the composed-task prompts and regressed on the earlier single-operation cases. In the local exploratory capability run, the raw decoder passed none of the 190 scorable tasks. Twenty coding tasks required unavailable local Docker images. The workflow repeats that diagnostic with the pinned workers.

## Evidence limits

The comparison against the earlier pilot changes the training set and the model size together. The number-binding scores measure operation selection and expression generation with numbers supplied by the adapter. The 210-task run measures the raw decoder in the small native adapter. Production qualification requires the served-model release gate, held-out product tests and a real Claude baseline.
