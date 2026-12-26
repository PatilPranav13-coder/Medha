# Native regression check for physical quantities

A signed-in test exposed two incorrect answers marked as checked. Given a constant force of 34 N along a 7 m displacement, the planner returned a stiffness of 4.8571429 N/m. At 9 m it returned 3.7777778 N/m. The requested work is 238 J and 306 J respectively. Division was arithmetically consistent with N/m. The quantity was wrong.

The verifier now compares the dimensions of the proposed result with the explicitly requested quantity before accepting or correcting an equation. It leaves the planner responsible for choosing the law. If the dimensions disagree, the unified planner declines that candidate. This guard cannot detect a wrong law that has the right dimensions, and it recognizes only a limited set of English requests.

| Signed-in outcome | Before | After |
| --- | ---: | ---: |
| Expected value and unit in the checked reply | 7 | 7 |
| Incorrect result marked as checked | 2 | 0 |
| Abstained | 9 | 11 |

The [18 reproducible cases](evidence/native-quantities.json) cover speed, resistance, power, work, density and force. Each family has a direct question, a change of one input and a rephrasing. Submit each prompt in a fresh conversation with web search off, the specified checkpoint and 64 reply tokens. Check the stored provider and model version. The successful cases were all three speed questions and the two direct forms for density and resistance. This is a targeted regression set with familiar topics, separate from the 210-task diagnostic. Correct coverage stayed at 7/18.

## Reproduction

Use [the native checkpoint settings](CAPACITY.md#check-a-local-medha-file) with the file matching the recorded digest. For this test I used a fresh local SQLite database, the FastAPI test client, a disposable Free account with consent and separate conversations with web search off. The HTTP stream had to finish and the stored assistant message had to identify the native provider and exact file digest. Each matched response also had to contain the expected number and unit and the planner verification marker. The 18 prompts are original regression inputs. No private chat transcripts, weights or credentials are in this evidence.

The unit-test suite also uses a controlled formula selection to check that an unknown or corrected result cannot receive the verified status. Run it from the repository root with `python -m unittest medha_local_llm.tests.test_science_mathcheck`. These tests isolate the guard from the model's ability to select the formula.
