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
