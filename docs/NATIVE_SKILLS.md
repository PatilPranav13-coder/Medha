# Medha native skill measurements

These experiments use small CPU models and original synthetic examples. They do not qualify a model for general assistant use. A shared transformer regression suite checks masking, cache shape and precision, zero-gradient masked batches and deterministic decoding. The 128-layer trillion-parameter preset counts **1,001,103,584,256** unique parameters on the PyTorch meta device. That check allocates no weights and says nothing about response quality.

## Coding

The 173,824-parameter decoder writes a complete file in a JSON submission. An independent restricted grammar checks every integer from −1 to 100 without executing generated code. Both languages, both endpoint choices, generation and repairs share the same interval split. Training excludes wording 3 and all five reserved endpoint pairs. Each row below contains 160 tasks. Closely related tasks share templates and endpoints.

| Validator set | Original 1,800 steps | 500 more steps with varied wording | 1,800 more steps with wider bounds |
| --- | ---: | ---: | ---: |
| Original held-out pairs | 152 | 160 | 160 |
| Both bounds increased by 11 | Unmeasured | 0 | 124 |
| Both bounds increased by 53 | Unmeasured | 0 | 154 |

The first eight misses were Python repairs. Training with additional phrasing from initialization scored 1/160 in one trial. Grouping the same interval repeatedly scored 0/160. Keeping the original vocabulary and reducing the learning rate for adaptation worked better in this run. For the last phase, the extra examples exclude every lower endpoint from 11 through 15 and 53 through 57. Repairs remain harder on the first shifted set, with 51/80 passing compared with 73/80 for generation. These tasks cover one family of two-comparison functions.

## Conversations and research

Every scenario uses generated history, including mistakes. All replies must match, including the last response and the source marker when requested. Evaluation reserves unordered pairs of voltage readings. The same sensor names, response forms and individual numbers occur in training. An incomplete generation counts as a miss.

| Experiment | Three-turn chats / 78 | Reworded chats / 78 | Value and citation / 156 | Correct abstentions / 78 |
| --- | ---: | ---: | ---: | ---: |
| Two layers, 1,800 steps | 3 | 2 | 0 | 78 |
| Three layers, copying curriculum, 3,000 steps | 78 | 1 | 25 | 13 |
| Four layers, more phrasing, 4,000 steps | 78 | 44 | 10 | 58 |
| Four layers, question before sources, 4,000 steps | 78 | 49 | 23 | 66 |

Rewording exposes a specific weakness. The question-first run recalled all 44 unchanged readings with a distracting second sensor and only 5 of 34 corrections when the wording changed. Reordering the question alone still left 133 of 156 answerable source questions wrong.

The workflow also runs version 5. This protocol asks the same four-layer decoder about each record separately. A passage that does not answer the question should produce an abstention. Two competing answers or an incomplete reply fail the case. The split withholds entire sensor and value combinations across prompts, corrections and both source positions. That changes the task distribution, so use the version 5 report separately from the table above. In each report, add the two source counts for the answerable score. Add the correction and recall counts for complete conversations.

### Broader tests

The last question in all 20 six-turn tasks previously included the three target values. All 20 now end with the same format request, with the details available in earlier turns. The native benchmark adapter also used to raise an exception at the runner's zero temperature. It now uses greedy decoding. Rerun any comparisons with the corrected task fingerprint.

In the local 170-task subset excluding sandboxed coding, the adapted coding model passed 2 formatting checks. The question-first decoder, the earlier three-layer decoder, and the prior 353,952-parameter coding and 63,648-parameter science checkpoints each passed 0/170. All scored 0/20 on six-turn recall. Short context windows can discard earlier messages. Format checks do not certify useful answers. The full GitHub workflow includes 40 additional coding tasks with isolated workers. A green workflow means the experiments ran successfully. The separately served model still has to pass the release gate and human review.

### Safeguards in the application

In 10 pairs of conflicting measurement passages with the wrong passage first, the old keyword search selected the wrong passage 10 times. It stripped minus signs, dropped single digits and mishandled scientific notation. Regression tests now require the correct passage to win in both orders. Vector scoring rescales extreme inputs before taking norms.

When research synthesis is enabled, Medha also checks common literal measurements against cited snippets before persisting or streaming the draft. An unsupported measurement triggers the existing source-excerpt fallback. This check cannot establish that a value refers to the right object, check all units, or verify a new calculation.

## Flowchart symbols

The optional library plugin uses a 115,416-parameter PyTorch model. A convolutional classifier recognizes one dark outline on a light background. A separate decoder predicts the distance to the outline from coordinates and the chosen class. Its output becomes a 128 × 128 grayscale PNG. It supports process, decision, connector, terminal, data and merge. The general image service remains separate.

| Synthetic evaluation | Initial training | After shift augmentation and extra negatives |
| --- | ---: | ---: |
| Centered symbols | 600/600 | 600/600 |
| Larger random translations | 205/600 | 581/600 |
| Random noise rejected | 100/100 | 100/100 |
| Filled silhouettes and stray strokes rejected | 77/160 | 160/160 |
| Generated variants recognized at three stroke widths | 18/18 | 18/18 |
| Mean outline intersection over union | 0.886 | 0.890 |

Training and evaluation use different seeds with the same synthetic geometry. The six default images also passed a signed-in generate, download, downsample and recognize test. Real sketches, photographs, complex diagrams and free-form text-to-image tasks remain unvalidated.

## Reproduce on CPU

Use Python 3.11, the existing backend development requirements and the CPU build of PyTorch 2.15.0. Use fresh output directories. The [workflow](../.github/workflows/native-skills.yml) records reports and checkpoints as temporary artifacts, outside Git.

```sh
export PYTHONPATH=backend:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m medha_local_llm.coding_specialist --adapt-steps 500 --out reports/skills/coding
python -m medha_local_llm.interval_lab --base reports/skills/coding/coding-specialist.pt --out reports/skills/transfer
python -m medha_local_llm.dialogue_lab --version 1 --steps 1800 --out reports/skills/chat1
python -m medha_local_llm.dialogue_lab --version 2 --steps 3000 --out reports/skills/chat2
python -m medha_local_llm.dialogue_lab --version 3 --out reports/skills/chat3
python -m medha_local_llm.dialogue_lab --version 4 --out reports/skills/chat4
python -m medha_local_llm.dialogue_lab --version 5 --steps 3200 --out reports/skills/chat5
export MEDHA_SYMBOL_DIR=reports/skills/symbols
python -m medha_local_llm.train_symbols --out "$MEDHA_SYMBOL_DIR"
python -m pytest -q backend/tests/native_symbols_acceptance.py
```

To enable the plugin, use the native backend build with `MEDHA_INSTALL_NATIVE=true`. Mount only the trusted `symbols.pt` read-only in the backend. Set `MEDHA_SYMBOL_CHECKPOINT` to the path inside the service and `MEDHA_SYMBOL_SHA256` to the independently trusted report digest. Restart after changing either setting. Enable **Flowchart symbols** in the project's library plugins. Generate a symbol there, or open a raster image and choose **Identify flowchart symbol**. The browser sends a 32 × 32 grayscale crop only after the click. The server does not retain that crop. The original project image and generated PNGs use the existing private library storage.

## Next decision

Keep these pilots out of general chat. The next comparison should use a self-hosted instruction checkpoint with sufficient history capacity, held-out multi-turn conversations, human ratings for helpfulness and tests of evidence attribution on separately authored documents. Review errors by category before deciding whether to train further. Keep any production promotion independent of the experimental workflow.
