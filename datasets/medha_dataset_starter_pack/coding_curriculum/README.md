# Nivaru coding curriculum

This starter covers generation, understanding, debugging, testing, repository engineering, and agentic coding. The bundled fixtures are original synthetic examples. The build replays the 15 exercises and exports candidate records with source provenance and observed verification results. It also exports four separate raw-code examples.

From the repository root, with Python 3.11+, Git, Node.js, a C++17 compiler, and Java 17+ available:

```sh
python datasets/medha_dataset_starter_pack/coding_curriculum/build.py --out /tmp/medha-coding-pack
```

| Output | Rows | Contents |
| --- | ---: | --- |
| `stage1_code_candidates.jsonl` | 4 | Raw Python, JavaScript, C++, and Java samples |
| `stage2_instruction_candidates.jsonl` | 7 | Four-language generation and exercises for understanding, debugging, and testing |
| `stage3_repository_candidates.jsonl` | 1 | Multi-file context, base hash, patch, and failing-then-passing regression and preservation checks |
| `stage4_reference_trajectories.jsonl` | 1 | Reference plan, observed inspection and tool commands, results, patch, and verified completion |
| `public_smoke_evaluation.jsonl` | 6 | One separate exercise per skill, including a second reference trajectory |

Debugging and repository exercises must fail for the expected reason before the patch. Existing repository tests run before and after the patch. Test-writing exercises must pass on the reference implementation and fail on a seeded defect. Understanding exercises verify the concrete outputs explained by the reference answer. These checks validate the bundled examples and leave factual review of the prose to the reviewer.

## Training handoff

The local replay runs only the bundled fixtures. It is evidence about fixture behavior, separate from the isolated verification and human-review requirements for promoting records. Every output has training eligibility disabled. The held sources and their pinned revisions are listed in the existing [source registry](../config/software_engineering_sources.json). The [stage plan](../config/coding_training_stages.json) specifies where each source belongs. The build imports no external corpus and starts no training job.

For Stages 2 and 3, the rows expose a candidate ID, task type, prompt, reference answer, and verification history. Use the existing `promote-sft` path after rights approval, independent review and isolated replay. Run external repository patches only through an isolated runner. Assign splits by upstream repository and task family, keeping related prompts, variants and solutions together. The six public smoke examples are excluded from the candidate exports. Because their answers are public, use separate sealed tasks for model evaluation.

The Stage 4 replay is a reference demonstration. A Nivaru training trajectory needs the identity of the Nivaru checkpoint and task fixture, a plan visible to the user, recorded tool calls with their outputs and status, the resulting patch, and independent replay of the regression and existing tests. Exclude secrets and private content from trace exports. Keep failed or unverified attempts available for diagnostic review. Approved positive trajectories require verified completion. This starter records zero Nivaru-generated trajectories.
