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

## Requested dimensions and scales in signed-in chat

The same local unified checkpoint returned 18 m/s for a request for acceleration and 9 ohms for conductance. It also certified m/s after a request for km per hour. The calculation agreed with the proposed unit in each case. It answered a different question.

The native verifier now checks more requested quantities, recognizes scaled units already used by the planner and rejects incomplete unit expressions. Word forms, spaces, parentheses and trailing instructions must not hide a requested conversion. The verifier can decline a proposal. It does not convert the answer, choose a law or alter the learned weights.

| Outcome on 100 prompts | Before | After |
| --- | ---: | ---: |
| Correct native result marked checked | 29 | 34 |
| Incorrect native result marked checked | 48 | 0 |
| Native planner declined | 21 | 64 |
| Separate resistor calculator, excluded from native scoring | 2 | 2 |

The [paired regression cases](evidence/native-requested-units.json) deliberately reuse four sets of measurements. They contain 36 compatible requests, 32 changes of quantity and 32 changes of requested scale. The 48 incorrect results comprised 22 wrong quantities and 26 wrong scales. All became abstentions. Five compatible requests recovered, including a resistance in kiloohms and a stiffness in millinewtons per millimetre. A millilitre is one cubic centimetre, so the comparison accepts 9 g/mL for 9 g/cm³. The two other replies came from a separate calculator in both runs.

Repeat the signed-in procedure above using the file digest and date in the new record. Use Engineering mode and the compact native system prompt for this 320-token checkpoint. Every prompt has its own conversation, with 25 conversations per temporary account. Compare the complete streamed text to the reloaded message and check the stored provider, message ID and checkpoint digest. Check both the numeric value and unit against the requested quantity. A null expected value flags a deliberately incompatible proposal. A future model that returns a different answer on such a prompt needs a fresh scientific assessment.

The offline unit tests replay the 48 previously wrong and 34 accepted equation candidates without loading weights. This isolates the verifier. It does not measure model selection, coverage of arbitrary language, or rate of errors on typical user questions. In particular, dimensional agreement alone cannot certify that a model chose the right law.
