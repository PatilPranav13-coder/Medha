# Native coding generalization pilot

Train and evaluate a research checkpoint for small Python functions of one integer argument. The model learns three original task families: affine transforms, clamping, and floor division after an offset. The earlier arithmetic tasks are retained as a regression panel. All prompts are generated in the repository. The run uses no external model outputs or user chats.

Each family has separate training, validation, and test parameter pairs. The same pair stays in the same split across prompt variants. Longer test prompts use wording held out from training. The tokenizer sees training prompts and reference answers only. The optimizer sees assistant answer tokens only. Checkpoint selection uses validation loss, and the emitted checkpoint is reloaded for the test score.

Each generated function must have the requested signature and agree with an independent reference on 51 numerical inputs, including negative and out-of-range values. A bounded AST checker scores the return expression without running the generated source.

The raw decoder emits both the expression and its numeric literals. The number-binding variant receives a prompt with one or two integer literals replaced by named slots. Its model generates an expression, then a deterministic AST pass restores those exact literals. The adapter preserves the operations the model generated. The report retains the raw model output beside the bound function. This variant tests operation selection and code composition when the values are supplied explicitly.

## Reproduce

Use the [GitHub Actions workflow](../.github/workflows/native-coding-generalization.yml) or run the following with the repository's PyTorch dependencies. An optional `--baseline-checkpoint` evaluates the earlier varied-prompt checkpoint on the same held-out tasks.

```sh
python -m medha_local_llm.coding_generalization \
  --out /tmp/medha-coding-generalization --steps 2200 --threads 2 --balanced
```

Run the raw control with `--mixed-wording` in place of `--balanced`. Use `--number-binding --mixed-wording` for a separate adapter comparison. Each run requires a fresh output directory. Mixed wording varies where the request for code appears and adds longer technical descriptions in the training split. A separate set of challenge prompts stays out of both training and validation.

The output contains the checkpoint, reproducible fixtures, and a report with dataset and checkpoint hashes, held-out loss, per-task outputs and scores. GitHub Actions reproduces the earlier pilot, trains all three variants, checks prompt alignment, and runs the exploratory 210-task capability bank against the balanced raw decoder. The artifact includes all three checkpoints and their reports.

## Balanced raw decoder

The original training schedule drew just 126 of its 3,294 examples from the earlier arithmetic families. Those families had no validation coverage. The new schedule draws two examples per family per step, adds varied technical requests, and holds out validation values for every operation. The tokenizer learns its merges with digits omitted so every numeral uses individual byte tokens. The loss gives those tokens four times the usual weight. The raw Transformer must generate all operations, punctuation and digits. No values are inserted after generation.

Use the mean of the six per-family validation losses to select a checkpoint. The 132 test inputs remain unchanged. Neither those inputs nor the additional 64 diagnostic prompts influence checkpoint selection. Baseline inference uses a separate random state so it cannot change the training batches. The old panel informed development, which limits its use as independent evidence.

### CPU measurements

Both current raw runs used 353,952 parameters, seed 128, two CPU threads, PyTorch 2.15.0 and 2,200 optimizer steps. The control used 3,294 training and 40 validation prompts. The balanced run used 8,082 training and 43 validation prompts. Validation selected step 2,200 with mean loss 0.0050, down from 6.2897 at initialization. A second local run reproduced the same 119 passes.

| Evaluation | Prior pilot | Raw control | Balanced raw |
| --- | ---: | ---: | ---: |
| Short composed tasks | 2/40 | 0/40 | 40/40 |
| Longer descriptions | 0/40 | 0/40 | 28/40 |
| Challenge wording | 0/40 | 0/40 | 40/40 |
| Prior arithmetic | 6/6 | 0/6 | 6/6 |
| Prior paraphrases | 1/6 | 0/6 | 5/6 |
| Total | 9/132 | 0/132 | 119/132 |
| Separate instrument wording | Unmeasured | 0/46 | 17/46 |
| Separate two-digit constants | Unmeasured | 0/18 | 0/18 |

The main panel covers 46 distinct operation and argument combinations. All 132 balanced input strings are unique and absent from training and validation. All twelve long affine-transform cases failed. The instrument panel asks about the same 46 combinations using new wording. The two-digit panel tests larger numbers outside training. Each score requires the right answer over all 51 probes. These six synthetic tasks measure a narrow skill.

Local balanced fixture SHA-256 was `7aea379ad6187b3b2373b698ed7236f2f4675eb9a41b2619501ffb28cb7621b6`. The reloaded local checkpoint SHA-256 was `0c6e5b12eb0efa0161aa4962a36b65ece2258fcbe5248e65533fa0c9ebdfa279`. Compare reported hashes within a run. Checkpoint metadata and numerical kernels can differ between machines.

### Tokenizer efficiency

The BPE trainer counts identical lexical pieces once and weights their pair frequencies by occurrence count. Training a 512-token vocabulary on every eighth balanced training row (1,011 prompt and answer pairs) used 18.57 CPU seconds before and 0.14 CPU seconds after the change, timed once locally using `time.process_time()`. Both merge tables were identical. This measures vocabulary fitting on a repetitive corpus only.

## Historical adapter experiment at 0efdf8d

The earlier adapter converted the 132 prompts to just 15 distinct model inputs. Six coincided with normalized training inputs and 80 with normalized validation inputs. The 108/132 result below measures the whole adapter pipeline. The reports now count overlaps and distinct input strings explicitly. The new raw control also isolates evaluation randomness and omits trailing padding in each batch, so historical training trajectories can differ.


The mixed-wording checkpoint has 353,952 parameters. Its CPU run used 3,294 training examples, 40 validation prompts and 2,200 optimizer steps, including repeated prompts for each training instance. Validation selected step 400, where answer-token loss was 0.0061, down from 6.1943 before training. The reloaded checkpoint had SHA-256 `e80387a122a76497dc62c3df514d2411a02997b6d6d2efef344a41a3d35f5971`.

| Held-out cases | Prior trained pilot | Raw decoder | Number binding | Number binding with mixed wording |
| --- | ---: | ---: | ---: | ---: |
| Short composed tasks | 2/40 | 0/40 | 40/40 | 40/40 |
| Longer descriptions | 0/40 | 0/40 | 0/40 | 40/40 |
| Fresh challenge wording | 0/40 | Unmeasured | Unmeasured | 26/40 |
| Prior arithmetic prompts | 6/6 | 0/6 | 6/6 | 2/6 |
| Prior arithmetic paraphrases | 1/6 | 0/6 | 2/6 | 0/6 |

The 132-case panel includes multiple phrasings of the same underlying task pairs. The mixed-wording run passed 108 cases. Its changes improved the composed-task prompts and regressed on the earlier single-operation cases. In the local exploratory capability run, the raw decoder passed none of the 190 scorable tasks. Twenty coding tasks required unavailable local Docker images. The original workflow completed with the pinned workers and scored 0/210 for that earlier raw checkpoint.

## Evidence limits

The comparison against the earlier pilot changes the training set and the model size together. The number-binding scores measure operation selection and expression generation with numbers supplied by the adapter. The 210-task run measures the raw decoder in the small native adapter. Production qualification requires the served-model release gate, held-out product tests and a real Claude baseline.
