# Medha native coding pilot

This experiment implements the smallest measured code-generation step from the [coding-model goals and data-pool specification](https://github.com/PatilPranav13-coder/Medha/pull/37). It runs the native Medha Transformer with assistant-target-only supervised training on original Python fixtures. The model starts with random weights. It generates complete functions for an arithmetic task family.

The runner reads the coding catalogue at a pinned Git commit and records its hash and rights statuses. The catalogue contains source pointers. It provides no approved shards to the runner. The pilot fixtures are generated locally for this experiment and contain no records from the catalogue, the six-skill pack, or external benchmarks. The report and checkpoint carry the fixture and catalogue fingerprints. The checkpoint is local and marked ineligible for production promotion.

## Reproduce

With the Model Lab's PyTorch dependencies installed:

```sh
git fetch origin refs/pull/37/head
python -m medha_local_llm.coding_pilot \
  --catalogue-commit 2847153956d66e1d12edf432e58de5940154ad62 \
  --out /tmp/medha-coding-pilot \
  --steps 1800 --diverse-prompts
```

The output directory must be new. It contains `original-fixtures.json`, `coding-pilot.pt`, and `report.json`. The program reloads the written checkpoint and evaluates it. Use a fresh output path with `--steps 800` and omit `--diverse-prompts` for the single-template comparison.

## Acceptance evidence

The split holds out six operator–constant combinations before expanding the training prompts. Evaluation checks the expected function signature and results for five inputs per task. A restricted AST interpreter evaluates generated arithmetic without executing arbitrary Python. Each reported pass requires all five inputs to match.

| Evaluation wording | Before training | After single-template training | After varied-prompt training |
| --- | ---: | ---: | ---: |
| Original template, held-out combinations | 0/6 | 6/6 | 6/6 |
| Longer paraphrase | 0/6 | 0/6 | 1/6 |
| Another unseen wording | 0/6 | 4/6 | 6/6 |

The two runs differ in prompt count and training steps, so the comparison does not isolate the effect of phrasing alone. The longer wording remains a clear failure mode. [Run records, generated answers and checkpoint hashes](../evals/capability/coding_pilot_cpu.json)

This gate covers a narrow part of Python generation. The larger goals still require rights-cleared manifests and data volumes, verified tasks for the other skills, broader sealed tests, actual repository and tool-task completion, and evaluation of approved defensive coding tasks. The native 1B path requires CUDA and approved shards. The existing pretraining pipeline can prepare local approved shards with split and checksum verification.

Treat the simple and paraphrased results as pilot diagnostics. They do not justify routing production coding requests to this checkpoint.

The [follow-up coding generalization pilot](MEDHA_CODING_GENERALIZATION.md) keeps these arithmetic cases as a regression panel and trains separate composed numerical tasks.
