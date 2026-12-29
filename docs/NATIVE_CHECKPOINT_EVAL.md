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
| Diagnostic fingerprint | `925ef48c3f0db99b1f178780ccb308a2325968d23c4a38b0e949d22a30d69392` | `2deba58c30d6b564799736e0fe04c6952bed49b2e0a322c4d97b1bdc875df849` |

The v3 pilot started from random weights. Training used the 6,141 synthetic conversations from `nivo_transfer.examples(refine=True)`, with dated system instructions cycling through code, engineering, code, research, architecture, code, research and code. Dates cycled from 26 to 10 December 2026, excluding the evaluation date of 27 December. The training set SHA-256 was `4abb414a1f70d34cab07b5b275f57f31a82e22a01724c16e4f5c437f6b9caa16`. The v3 tokenizer learned 1,440 IDs from those conversations alone. The run used three layers, width 96, four query heads, two KV heads, batch size 12, assistant-only loss, seed 42, initial learning rate 0.0015 and 1,200 updates. The context window describes capacity only.

The signed-in test verified 100/100 streamed answers against stored text and the checkpoint digest. The decoder matched one speed substitution out of the 100 engineering questions. None of the 111 held-out Python prompts passed the restricted arithmetic-expression checker. That checker compares simple functions without running generated code. These templated questions reuse task families and expected answers across phrasings. They cannot establish research or repository-level coding ability.

### Paired search-off prompt replay

The original training wrapper omitted the workspace's final sentence about offline search. To isolate that difference, we continued the same native parent twice for 360 updates each. One run kept the original prefix. The other appended `SEARCH_OFF_NOTICE` to the system message of every training row. Both reused the parent's tokenizer, batch size 12, initial learning rate 0.0008 and batch seed 157. The 50,027 supervised targets and row order matched. The order digest was `9ee43df77ac210084f61eea47b34720eab9c8157cbfa0060ebee925c6dd39b01`. Dropout can still consume different random numbers as input lengths change.

| CPU decoder | Signed-in engineering | Restricted Python | Knowledge and instructions | Distinct replies on those 100 items |
| --- | ---: | ---: | ---: | ---: |
| Original v3 pilot | 1/100 | 0/111 | 0/100 | 93 |
| Continue with original prefix | 1/100 | 0/111 | 0/100 | 89 |
| Continue with search-off notice | 1/100 | 0/111 | 0/100 | 61 |

The continuation digests were `0cc45b8de9450936e92d1cfb1497dd34f8b15c772e9460227be586d6b5749294` for the control and `008624707f5ddf391c29abc47d9b01a3d18d7f1c96ec56d68f723094cd30dc82` for the changed prefix. The engineering panel used the same 100 questions with search off, a fresh conversation per test and 68 distinct expected substitutions. All 300 replies matched their saved text and model identities. The Python prompts come from the Python and affine groups of `nivo_transfer.probe_sets()`. All runs used 48 output IDs. Adding the notice gave no measured benefit.

At revision `0a2d027`, before importing the new tokenizer changes from main, the full diagnostic bank returned all 310 turns per decoder with no history drops. Each decoder passed 0 of 190 scorable tasks. The other 20 required unavailable Docker workers. The strict checkpoint preflight stopped with exit code 2. The 100 knowledge and instruction items are included in the bank. A separate rerun of those 100 items with the updated tokenizer preserved both original v2 and v3 results above. The fingerprints in the earlier table refer to that rerun.

These small pilots are independent of the [multilingual instruction checkpoints](NIVO_INSTRUCTIONS.md) on main. No production weights changed.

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

## Numeric supervision in the chat workspace

These local CPU trials used the 443,040-parameter v3 pilot with the original Nivo prompt dated 27 December 2026, before the Nivaru integration. The [aggregate records](evidence/native-workspace-numbers.json) identify each checkpoint, training inputs, batch order and panel. Keep these experiments separate from the installed model and from release qualification.

| Training | Familiar set /100 | New wording /100 | Two-digit holdout /100 | Small Python functions /111 |
| --- | ---: | ---: | ---: | ---: |
| Starting v3 pilot | 1 | 0 | 0 | 0 |
| Ordinary continuation | 8 | 0 | 0 | 71 |
| Numeric copy loss | 82 | 27 | 0 | 67 |
| Further two-digit training | 13 | 0 | 0 | 23 |

The two middle rows used identical batches and 280,147 supervised targets over 1,400 short-prompt updates and 600 with the offline workspace instructions. Only the auxiliary numeric copy weight changed, from zero to 0.25. The last row added 1,600 updates with short prompts. No checkpoint was promoted.

The engineering checks require the exact expression with substituted numbers and a unit, before calculating the answer. Each set covers force, pressure, speed and voltage. The first has 68 distinct target strings. On the second, the numeric run passed 27/48 one-digit and 0/52 two-digit prompts. The app routed 20 personal-measurement prompts to private evidence. Calling the decoder directly on all 100 scored 35. The Python probes use a restricted expression checker for small arithmetic functions.

On the last 100 held-out questions, using the last checkpoint with the same sampler and seeds produced 39 matches with the user question alone and zero with the offline workspace instructions. All 200 generations reached EOS. Preserve the real instructions and privacy routing in future trials. Short-prompt loss alone failed to predict chat quality.

## Two-digit readings with the workspace instructions

The earlier numeric loss could reward a digit of 21 copied from 12. A value in an earlier user question could also attract attention after the user changed it. The corrected loss restricts eligible sources to the current request and matches complete decimal token runs at the same offset. This changes training only. Test the loss separately with `python -m unittest medha_local_llm.tests.test_numeric_copy`.

Starting from the same two-digit pilot, we ran two CPU continuations on identical batches. Both used the current Nivaru instructions, varied dates, short prompts, Engineering and Code modes, and both orders of the same training measurements. Each ran 1,050 updates of ten examples with 133,380 supervised tokens. Within a minibatch the shared prefix was evaluated once with gradients enabled. Loss and gradients were checked against full-prompt training with dropout disabled. The only difference between continuations was which source digits received auxiliary credit.

| Checkpoint | First rendering /100 | Order swapped /100 | Correct both ways /100 |
| --- | ---: | ---: | ---: |
| Parent | 0 | 0 | 0 |
| Previous digit rule | 89 | 89 | 84 |
| Current-turn whole runs | 88 | 90 | 80 |

We froze 100 distinct pairs of two-digit inputs before training, using 31 values absent from the pilot training and validation measurements. Each of four topics had 25 examples. Swapping the presentation order preserved the correct expression, including the order of division. All 600 responses used the native decoder in fresh signed-in Engineering chats with search disabled. The streamed text, saved text, system prompt and model receipts were checked. See [aggregate measurements and digests](evidence/native-numeric-runs.json).

The new training mixture improved substitution on these four formula families. Both continuations got 178/200 overall and the control was more consistent across word orders. These data give no evidence of higher accuracy from the alignment correction itself. This panel checks exact substitution with units before arithmetic. It cannot qualify a checkpoint for general chat or engineering calculations.
