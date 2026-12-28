# Native coding specialist experiment

Nivaru's 173,824-parameter Transformer learned to write and repair a single
integer-range validator in Python and TypeScript. With the same 160 prompts,
the random initialisation scored **0/160** and the reloaded trained checkpoint
scored **124/160 (77.5%)**. All 160 baseline responses hit the output limit.
After training, 32 responses had incorrect boundary behaviour and four failed
the required JSON format. All 36 failures were in Python.

| Subset | Before | After |
| --- | ---: | ---: |
| Python | 0/80 | 44/80 |
| TypeScript | 0/80 | 80/80 |
| Write a new validator | 0/80 | 64/80 |
| Repair a boundary defect | 0/80 | 60/80 |
| Familiar wording | 0/80 | 64/80 |
| Held-out wording | 0/80 | 60/80 |

Each pair of rows partitions the same evaluation. The 160 prompts are variants
of just five held-out intervals. They share a grammar and vocabulary with the
training examples. The experiment does not establish general coding ability,
project planning, hardware control or the ability to build a complete app.
The checkpoint is ineligible for production and has no effect on the default
chat model or App Developer planner.

## Method

[The generator](../medha_local_llm/coding_specialist.py) splits the 25 pairs of
lower and upper endpoints **before** varying language, inclusion of each
endpoint, task and wording. Training uses 960 original prompts from 20 pairs.
The remaining five pairs use both a familiar and a reserved wording. Endpoint
values may recur individually across the split. No downloaded examples,
pretrained weights or user conversations entered this run.

The byte BPE vocabulary was fitted on training text alone. The three-layer
model learned only assistant tokens with the [shared supervised batch
helper](../medha_local_llm/coding_pilot.py). The recorded CPU run used
PyTorch 2.15.0+cpu, seed 413, sampler seed 414, batch size 12, AdamW at 0.002
and 1,800 steps. The optimiser loop took 377.938 seconds.

Greedy decoding allows up to 72 generated tokens including a required stop
token. A strict parser checks the specialist response, assigned file and a
limited comparison grammar. It interprets the comparisons for integers from
−1 through 100 and checks membership in the reference range. This scorer
never executes generated source. Equivalent implementations outside the
grammar can fail. Compilation and runtime evidence come from a separate test.

## Reproduce from the repository root

Use the existing CPU model environment and a fresh output directory.

```sh
python -m medha_local_llm.coding_specialist --out reports/native-coding-wp1 --steps 1800
python -m unittest discover -s medha_local_llm/tests -p "test_coding*.py"
```

The run writes `original.json`, `predictions.json`, `report.json` and
`coding-specialist.pt` locally. Keep weights and generated outputs out of Git.
Compare the report and per-case predictions with the
[recorded CPU result](../evals/capability/coding_specialist_cpu.json),
which includes the dataset, generator, prediction and checkpoint digests,
failure indices and two selected successful repairs. The checkpoint digest
identifies this run only. Hardware and library versions can affect reruns.

## Replay two captured repairs

[The application tests](../backend/tests/test_factory_native_specialist.py)
take case 3 (Python) and case 7 (TypeScript) from the recorded outputs. Both
restore the inclusive lower bound of 0 for the interval from 0 to 10.
The model wrote just the validator. The application and its tests are fixed
fixtures. The historical sample key `node_web` selects the `node_server@1`
profile for this replay.

```sh
python -m pytest -q -rs backend/tests/test_factory_native_specialist.py
```

The default run verifies hashes, module ownership and packaging, and skips the
two Docker cases. For execution, use the reviewed Python and Node server images
and limits in the [Linux isolation job](../.github/workflows/medha-workspace.yml).
On a prepared worker with the corresponding image IDs set, require both cases.

```sh
MEDHA_REQUIRE_AGENT_DOCKER_TESTS=1 python -m pytest -v -rs backend/tests/test_factory_native_specialist.py
```

Each isolated replay first reintroduces the original defect and requires a
measured test failure. The captured repair must then pass with unchanged tests,
a different source digest and a successful application startup. The Node
server additionally requires a verified compiler, API and Chromium receipt.
A skipped case supplies no execution evidence.
