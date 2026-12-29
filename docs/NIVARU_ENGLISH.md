# Nivaru English reasoning and response diversity

This CPU experiment continues the [v5 research checkpoint](NIVARU_INFERENCE.md). The first stage adds an optional version 6 readout. The [second stage](NIVARU_CORE.md) trains the Transformer itself. Use the checkpoints separately when comparing them. Application routing is unchanged.

## What changed in the first stage

* The network retains all 100 Transformer blocks, the same 8,192-token vocabulary and 192-token context. The v6 checkpoint has 12,318,075 parameters. We trained 456,718 new parameters. All 942 tensors in the previous checkpoint and the tokenizer remained unchanged.
* A direction classifier learned from 23 predicates including negative examples over 300 optimizer steps. A parser turns affirmative and negative premises into inputs for the existing neural evidence propagation module. It handles some bare plurals, ordering verbs, prerequisites, changes in state and ability exclusions. Evidence for a consequence alone leaves its cause undetermined. Calendar offsets and equal groups use deterministic integer operations.
* A neural classifier scores intent and phrasing. A GRU decodes one of 35 learned sequences from the selected code. The model trains on 307 authored examples for 400 updates including negative examples. Earlier assistant output can rule out a duplicate within the current chat prefix. The model ignores case and punctuation in that comparison. It never uses assistant replies as user facts. Trusted role boundaries, older checkpoint formats and the base decoder remain in place.
* This is a small repertoire. Repetition can return in a new chat, outside the context window or after the useful alternatives run out. Unsupported tasks fall through to the base model. On 42 unrelated probes the specialized readout proposed zero replies.

## Results with the readout enabled

| Generated answers | v5 | v6 |
| --- | ---: | ---: |
| Eight previous reasoning failures | 0/8 | 8/8 |
| Structured variations across seven families | 0/63 | 63/63 |
| New combinations after training | 0/8 | 8/8 |
| Less structured questions after training | 1/8 | 1/8 |
| Prior complete preference conversations | 16/16 | 16/16 |
| Changed openings and edits, all turns | 14/16 | 14/16 |
| Additional informal edits, all turns | 4/8 | 4/8 |
| Earlier retention cases, exact matches | 902/1,050 | 902/1,050 |

The eight problems and the 63 variations informed design. They check specific language constructions and include reversed and unknown cases. The additional examples in `unseen.py` were written after the first-stage weights were final. No broad reasoning or fluency score can be inferred. The v6 depth audit retained the prior 2,141/2,281 fixed-history score and all the recorded generated-history counts. The retention comparison found no individual wins or losses.

| Conversation checks | v5 | v6 |
| --- | ---: | ---: |
| Twenty single turns containing an expected phrase | 17 | 20 |
| Distinct matching replies on those turns | 5 | 17 |
| Repeated-intent turns matching a cue | 10/15 | 15/15 |
| Duplicates within those five short chats | 6 | 0 |
| Earlier mixed chats, original single cue per turn | 12/12 | 5/12 |
| Same mixed chats, broader pre-existing phrase list | 12/12 | 12/12 |
| New mixed conversations, broader phrase list | 6/15 | 9/15 |
| Duplicates in the new mixed conversations | 2 | 0 |

The earlier test looked for a single substring such as “glad” after gratitude. “You're welcome!” misses that check. The broader list comes from `scripts.audit_informal`. Neither test establishes conversational quality. Only one of five new mixed chats in each model passed every turn. A score requires an end marker and a match. A duplicate is a repeated sequence of lowercased words within the dialogue.

No evaluation utterance from the 20 single or 15 repeated-intent turns matched the practice file word for word after basic normalization. Removing fillers and hashing features reduced 10 single turns and three repeated-intent turns to training inputs. The 15 new mixed turns had zero such matches.
