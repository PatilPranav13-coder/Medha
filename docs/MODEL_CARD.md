# Nivaru model card

## Native model family

Nivaru uses a decoder-only Transformer and byte-level BPE developed in this repository. Pretraining starts from random weights. Each checkpoint keeps its own tokenizer, control IDs and configuration. Optional external adapters are separate from this native training and inference path.

## Evidence and limits

| Track | Evidence | Limit |
| --- | --- | --- |
| [Supervised chat pilot](NIVO_CHAT_PILOT.md) | The 366,240-parameter v2 candidate matched 145 of 225 development answers, then 57 of 142 separate wording probes. | A single training seed and authored prompts. The candidate missed all six Python and all 34 Hindi transfer prompts. |
| [Workspace prompt comparison](NIVO_CHAT_PILOT.md#training-on-the-workspace-prompt) | A separate Windows v2 pair improved from 0/12 to 7/12 signed-in replies and 11/142 to 69/142 separate wording matches. | Direct responses slipped from 7/12 to 6/12. The workspace-trained model matched 1/6 separate Python prompts and 0/34 Hindi prompts. |
| [V3 coding and equations](NIVO_TRANSFER.md) | The earlier refined checkpoint matched 733/748 authored examples without the workspace prompt. | Reused templates and a 0/68 two-digit check limit interpretation. No signed-in score for this checkpoint. |
| [Instruction and dialogue pilot](NIVO_INSTRUCTIONS.md) | The refined 1.09M model completed 25/66 conversations in the later check. | It missed 40/40 new list programs. These are separate experimental weights. |
| [1B preset](MEDHA_1B_RESEARCH.md) | The preset defines 1,006,751,232 parameters. Tiny CPU fixtures exercise training and resume. | Full pretraining and downstream evaluation remain unverified. |
| [1T design](MEDHA_1T_RESEARCH.md) | The metadata-only calculation reports 1,001,103,584,256 unique dense parameters. | No trained trillion-parameter checkpoint or full-scale training run is available. |
| [Distributed training](MEDHA_DISTRIBUTED_TRAINING.md) | The test harness checks small-model loss, partitioning and resume. | CUDA and NCCL validation, sustained throughput and production capacity remain unmeasured. |

The first row comes from the original [v2 experiment](https://github.com/PatilPranav13-coder/Medha/blob/de1974657c3ecda3e31bc3a61fb2474cec6fe758/docs/NIVO_CHAT_PILOT.md). A successful integration test cannot establish that another checkpoint will reproduce those scores.

## Training and release boundaries

- Use owned, licensed or explicitly permitted data. Keep provenance and attribution with the corpus. Protect evaluation examples and their near duplicates from training and model selection.
- Keep corpora, checkpoints and optimizer state outside Git. Save new experiments separately from the assistant configuration. Load versioned weights with their original tokenizer.
- Treat output as experimental. Review calculations and citations independently. Never use a checkpoint for safety-critical engineering sign-off.
- No native checkpoint is qualified for public production use. Qualification requires independent capability, reliability, safety and load measurements on the exact candidate and serving hardware.
