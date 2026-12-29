# Does Nivo have enough information to calculate?

**Keep the installed checkpoint unchanged.** A new experimental classifier increased the number of complete pairs answered correctly, but still let through 33 calculations on 84 questions that lacked necessary information. The installed system made 26 such errors.

This experiment used the Medha prototype on the native research branch at `6da27bb`. The Nivo product rename on main preserves historical checkpoint names. No new model serves the app.

## Two unseen panels

Each of 84 pairs has one complete question and one incomplete question using the same two measurements and target quantity. A pair passes only when the system supplies the correct value and unit for the first and abstains on the second. Each panel has six pairs per topic over seven topics. Higher is better except in the unsupported column.

| System | Correct calculations / 84 | Unsupported answers / 84 | Correct abstentions / 84 | Both right, A / 42 | Both right, B / 42 | Both / 84 |
|---|---:|---:|---:|---:|---:|---:|
| Installed prototype | 30 | 26 | 58 | 3 | 2 | 5 |
| Expanded planner | 50 | 46 | 38 | 6 | 0 | 6 |
| Expanded with earlier classifier | 48 | 40 | 44 | 10 | 0 | 10 |
| Expanded with calibrated head, primary | 45 | 33 | 51 | 11 | 3 | 14 |
| Expanded with same head at zero logit, diagnostic | 26 | 18 | 66 | 12 | 1 | 13 |

The primary model recovered 15 more correct calculations than the installed system and made 7 more unsupported calculations. Compared with the expanded planner alone, it prevented 13 unsupported answers at a cost of 5 correct calculations. Tightening the threshold to zero gave up another 19 correct calculations. Panel B was particularly difficult. The calibrated system got both answers right in only 3 of 42 pairs. No threshold here is ready for deployment.

## Method

- The experimental component is a CPU neural classifier with 17,857 parameters, trained from scratch on 170 original pairs. It uses recurring differences in number-masked text features, a 16-unit hidden layer, binary classification loss and a paired ranking loss. The decoder weights remain fixed. The classifier can reject a proposed formula. It cannot create a new answer or override arithmetic checks.
- Calibration used 49 separate pairs. The threshold was selected for fewest unsupported passes while keeping at least 90% of complete calibration cases. It passed 46 of 49 complete and 34 of 49 incomplete cases. The zero-logit comparison was specified separately before opening either blind panel. The classifier and operating points remained fixed during testing.
- Each comparison used a compact system prompt, a fresh single turn, greedy selection and at most 64 new tokens. Every case counted. There were no context exclusions. The test covered speed, density, force, work, power, resistance and stiffness. Older 100-question panels were replayed separately. They were already known and do not enter the blind comparison.
- The two synthetic panels used distinct numbers from 171–239 and 241–329. The evaluator checks masked duplicates against training and development prompts and prior panels. It recomputes the references, checks pairing and compares the targeted checked-answer format. It does not independently verify physical assumptions or score the quality of the explanation. Independent expert review and new real research questions are still required.
- This narrow test gives no evidence of parity with a general assistant. It did not run a competing provider. The standalone head and selected planner were used only in private evaluation processes. The prototype has no trillion-parameter checkpoint.

## Replay and failures by topic

A fresh fit produced identical weights. Repeating each generation separately reproduced all 1,840 classifications from five configurations across the 168 blind and 200 earlier questions. The [replay record](evidence/paired-science.json) lists hashes, outcomes and counts by subject. Of the five pairs that the original system handled correctly, the primary candidate retained two and lost three. It gained twelve others. The largest source of unsupported answers was density, with 10 of 12 incomplete questions answered. In power, only two of twelve complete questions were solved.

## Reproduction

Run the [paired model tests](../medha_local_llm/tests/test_paired_evidence.py) and [scoring tests](../medha_local_llm/tests/test_science_pairs.py) from the research checkout.

```sh
python -m unittest medha_local_llm.tests.test_paired_evidence medha_local_llm.tests.test_science_pairs
```

The full local comparison requires the original private native checkpoint and the earlier study inputs. Only synthetic rows and aggregate measurements belong in experiment reports. Raw generated responses, weights, credentials and account data stay out of Git. See the [earlier quantity regression](NATIVE_QUANTITY_CHECKS.md) for the distinction between unit checks and physical assumptions.
