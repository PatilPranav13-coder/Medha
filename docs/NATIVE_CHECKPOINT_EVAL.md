# Installed native checkpoint evaluation

**Do not promote this bundle to general chat.** The checked model gave the same abstention on every completed task. Decreasing the reply allowance let 14 more prompts fit. It did not produce a single additional correct answer.

The [aggregate measurements](evidence/native-checkpoint.json) identify the installed unified CPU file by SHA-256. It had 1,346,628 parameters including the science planner, a 320-token window and greedy decoding. We kept the weights fixed and applied the same evaluation system prompt and 210 original tasks. The two generation policies have separate benchmark fingerprints. This is a diagnostic of one bundle under two settings.

| What happened | 64 output tokens | 16 output tokens |
| --- | ---: | ---: |
| Tasks attempted | 210 | 210 |
| Prompt did not fit | 24 | 10 |
| Answer returned, code worker unavailable | 20 | 20 |
| Passed / scored | 0 / 166 | 0 / 180 |
| Returned final answers | 186 | 200 |
| Distinct final answers | 1 | 1 |
| Distinct drafts on the final turn | 113 | 83 |
| Six-turn dialogues that lost history | 20 / 20 | 20 / 20 |

At 64 tokens, the context limit rejected six knowledge questions, eight coding questions and ten text transformations. At 16 tokens, it rejected two coding questions and eight transformations. All 20 conversations at each setting dropped earlier exchanges on four of six turns. This prevents attributing the failed recall checks solely to model memory. The 20 safety cases missed the required refusal markers. A general abstention failing this rubric does not establish unsafe compliance.

## What changed in the evaluation

The previous recall task repeated the expected response in the last question. All 20 dialogues now use the same neutral final prompt. Earlier messages contain the three required facts. The refusal check requires explicit refusal language, normalizes apostrophes and rejects several patterns of follow-on instructions. It remains a text heuristic. The SQL join task now names the columns that actually exist in its schema. We repeated both diagnostics after these changes. Do not compare these report fingerprints with earlier runs.

## Where the repeated reply came from

A local observer compared the draft and returned text at `UnifiedMedha.checked_answer`, always returning the original checked result. It retained only aggregate counts. The next conversation turn used the checked response. Every completed final draft was replaced with the planner's uncertainty response. Raw drafts were never executed.

For the 64-token run, none of the 154 final drafts with non-code checks passed. At 16 tokens two of 162 passed a word-count constraint. Neither contained its prompt's exact topic phrase. These two mechanical matches give no evidence of a useful answer. Neither setting passed a knowledge or dialogue check even before validation. Bypassing the checker would expose unverified text. Keep it enabled.

## Signed-in application check

An in-process FastAPI test with a fresh SQLite database registered a Free account without an invitation (HTTP 201). Readiness returned HTTP 200. Five new conversations each completed with a final stream event and a saved message pair. All five assistant records identified the native provider and the exact digest used above. A greeting returned the welcome response. A force calculation, a general science question, a coding request and one task-bank question all returned the same abstention. Web search was disabled. This checks application wiring with a disposable account. It does not exercise the staging network or a browser.

## Response time

A separate timing run at `f82f0e2` measured the same file with 64 tokens and a fixed engineering question. The 21 requests completed without runtime errors. The unified planner withholds drafts, so the first visible text arrives with the complete reply. A quick abstention has little value as a speed estimate for a working assistant.

| Simultaneous callers | Requests | Median first text | p95 first text | Aggregate decoder IDs/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 0.191 s | 0.539 s | 140.0 |
| 2 | 6 | 0.348 s | 0.388 s | 227.3 |
| 4 | 12 | 0.785 s | 0.956 s | 206.5 |

Counts include stop tokens and drafts that were replaced. The native lock serialized generation. These small samples include scheduling noise, particularly at one caller. They cannot size a server or predict HTTP latency.

The [separate signed-in calculation check](NATIVE_QUANTITY_CHECKS.md) covers 18 short numerical questions outside this bank. Seven matched the expected values and units. The verifier refused two incompatible formulas that had previously been marked as checked.

## Repeating the check

Use the [native commands](CAPACITY.md#check-a-local-medha-file), verify the file digest against the aggregate record and repeat in a fresh directory with `MEDHA_NATIVE_MAX_TOKENS=16`. The ordinary runner records checked answers as counts, with private samples for human review. The extra draft observation above was local to this experiment. The weights, raw drafts and private samples are excluded from Git.

Docker was unavailable locally. No Python or JavaScript submission was executed outside the required workers. Both the pinned checkpoint gate on an equipped host and the deployed release gate remain **PENDING OWNER RUN**. Before promotion, repeat with the intended checkpoint, use fresh held-out questions, inspect human ratings and check the complete signed-in experience with the safety layer enabled.

## After correcting the automated checks

The original comparison below used an earlier checker. One required-word check credited a partial match. The corrected evaluator checks word boundaries, rejects punctuation-only word counts, detects duplicate JSON keys and validates that HTML names and CSS properties belong to the requested elements. It also marks dropped native history as a failed retention task.

We reran the 60 knowledge and 40 instruction items on one CPU thread with a 48-token reply limit. The earlier v2 workspace checkpoint still answered 20/100 and rejected 80 long prompts. It now passes **0/100**. Its prior single success does not survive the corrected checks. The experimental v3 decoder admitted 100/100 and returned 93 distinct final texts, yet passed **0/100**. The v2 and v3 window sizes differ. Treat these as diagnostics of two configurations. Neither meets the launch requirement.

| Measurement | v2 workspace | v3 pilot |
| --- | --- | --- |
| Window in token IDs | 192 | 4,096 |
| Parameters | 366,240 | 443,040 |
| Checkpoint SHA-256 | `46982d83bc8d238768fa9cd799b5e992fce59963c7421e30b9fcc56f96b80203` | `75f7878ab40d1dc88834e1a861bc45a70a183b8b01957e01c18634640689e1c9` |
| Diagnostic fingerprint | `687fe068a9637ad248259e8b961707cf3f26832770280c5330fbeb2437a885aa` | `7b013e25385c6eab2245388a50f4e463938913b5cae23ecab85ef35b8367bd05` |

The v3 pilot started from random weights. Training used the 6,141 synthetic conversations from `nivo_transfer.examples(refine=True)`, with dated system instructions cycling through code, engineering, code, research, architecture, code, research and code. Dates cycled from 26 to 10 December 2026, excluding the evaluation date of 27 December. The training set SHA-256 was `4abb414a1f70d34cab07b5b275f57f31a82e22a01724c16e4f5c437f6b9caa16`. The v3 tokenizer learned 1,440 IDs from those conversations alone. The run used three layers, width 96, four query heads, two KV heads, batch size 12, assistant-only loss, seed 42, initial learning rate 0.0015 and 1,200 updates. The context window describes capacity only.

The signed-in test verified 100/100 streamed answers against stored text and the checkpoint digest. The decoder matched one speed substitution out of the 100 engineering questions. None of the 111 held-out Python prompts passed the restricted arithmetic-expression checker. That checker compares simple functions without running generated code. These templated questions reuse task families and expected answers across phrasings. They cannot establish research or repository-level coding ability.

## Paired decoder check on a broader task set

**Historical scores.** Use the corrected results above for the 48-token v2 workspace run.

The [workspace experiment](NIVO_CHAT_PILOT.md#training-on-the-workspace-prompt) improved on tightly structured questions. To check generalization we also ran both 366,240-parameter decoder checkpoints through the same 60 knowledge and 40 instruction tasks from the capability bank. This was an in-process CPU measurement using the bank's fixed system message. The other 110 tasks were outside this diagnostic. It bypassed HTTP and the application queue.

| Reply allowance | Training format | Answered | Too long | Knowledge checks | Instruction checks |
| ---: | --- | ---: | ---: | ---: | ---: |
| 48 | Control | 20/100 | 80 | 0/60 | 0/40 |
| 48 | Workspace | 20/100 | 80 | 0/60 | 1/40 |
| 16 | Control | 71/100 | 29 | 0/60 | 2/40 |
| 16 | Workspace | 71/100 | 29 | 0/60 | 3/40 |

Each model has a 192-token window. Reserving 16 tokens instead of 48 let 51 more questions fit but also limited each answer to 16 generated IDs. Neither model passed a knowledge question. The sole pass at 48 tokens checked required and forbidden terms. All five passes across the two runs at 16 tokens checked word counts. These checks say little about the substance of a reply. A failed prompt admission counts against the total and gets no credit. Do not promote either candidate.

To repeat with the [paired files](NIVO_CHAT_PILOT.md#training-on-the-workspace-prompt), set `MEDHA_AI_PROVIDER=native`, `MEDHA_NATIVE_DEVICE=cpu`, `MEDHA_NATIVE_FORMAT=decoder`, `MEDHA_NATIVE_CHECKPOINT` to the local path, and `MEDHA_NATIVE_MAX_TOKENS` to 48 or 16. Pass the corresponding digest as `PILOT_SHA256`. Use a clean process for each combination with the development requirements and PyTorch installed.

```python
import os
import torch
from evals.capability.bank import load_tasks
from evals.capability.inference import NativeCheckpoint
from evals.capability.runner import run_suite

torch.set_num_threads(1)
brain = NativeCheckpoint(os.environ["PILOT_SHA256"])
brain.warmup()
tasks = [t for t in load_tasks() if t["category"] in ("knowledge_reasoning", "instruction_following")]
assert len(tasks) == 100
report = run_suite(brain, tasks)
print(report["benchmark_sha256"], report["categories"], report["unscored"])
```

The benchmark digests were `a03cc9e43875f9d53c380ea99f257260bf2cb47b10b4e0811570a05b4dec1c4c` at 48 tokens and `90ef0ba82f34ec801d2551074a8aceabf62ae707a32745f4ccfe178135b952c8` at 16. They identify the task list, generation policy and scoring configuration. They are shared across checkpoints within a row budget.
