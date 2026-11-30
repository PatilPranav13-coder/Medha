# Engineering and scientific reasoning

These 22 public development tasks cover 11 quantity calculations, three uncertainty estimates, four underdetermined problems and four evidence-synthesis cases. The bank includes mechanical power, runoff, electrical loads, orbital imaging storage, solution blending, manufacturing, energy, software performance, environmental deposition, fiber optics, thermal expansion and experimental design. Each task includes a worked solution in `cases.py`. Only the question and common answer instructions reach the model.

The evidence cases supply three short records each. The model selects a bounded conclusion and cites every record needed to establish it. The cases cover confounded irrigation data, opposing results on two cooling rigs, a sensor certificate outside its tested range and a matched software comparison. The scorer distinguishes a false conclusion from missing, irrelevant, repeated or invented evidence.

Run from the repository root.

```sh
python -m unittest discover -s evals/engineering
python -m evals.engineering --brain stub --model stub --out reports/engineering/stub.json
python -m evals.engineering --brain medha --checkpoint path/to/model.pt --model YOUR_CHECKPOINT_LABEL --out reports/engineering/native.json
python -m evals.engineering --brain openai_compat --model YOUR_LOCAL_TAG --out reports/engineering/local.json
```

For a native Medha run, supply a model-only version-2 export via `--checkpoint` or `MEDHA_EXPERIMENTAL_CHECKPOINT`. The report records the checkpoint SHA-256 and native sampling seed. The shared native inference adapter trims the oldest prompt tokens when it reaches the context budget. A tiny checkpoint may therefore receive only part of a problem. For an OpenAI-compatible server set `MEDHA_BRAIN_BASE_URL` to its chat API base URL.

The repository's 12-case `evals.capability.research_1b` smoke suite remains a separate check. It uses questions accompanied by formula or evidence notes. This wider public suite adds cases that require choosing uncertainty models, identifying confounders and interpreting conflicting results across sectors.

## Pilot measurement, 30 November 2026

The locally pretrained `medha-tiny-science-pilot-96` checkpoint scored **0/22** at seed 42. All 22 responses failed the JSON format check. Its SHA-256 was `5868748789dde524834e7633fc5b04796aade1df3fb9255f4b41a5cafb7d9241`. The native adapter reserved 32 output tokens in the 128-token context. With this checkpoint's tokenizer, full prompts ranged from 414 to 573 tokens. All 22 were truncated, and 18 user questions exceeded the remaining 96-token prompt budget even when counted with only the user and assistant role markers. A future checkpoint needs a context window that retains the full task and its requested response before this score can distinguish scientific errors from missing instructions.

The score is the number of complete correct answers divided by all attempted tasks. The report gives pass counts per sector and failure counts for output format, units, central value, uncertainty, missing assumptions and provider errors. Numeric answers allow 0.2% relative tolerance or 1e-9 absolute tolerance. The unit must use the spelling requested in the prompt. A missing-input answer must identify the needed input with one of the supplied codes. Reports contain identifiers and outcomes only. A provider error leaves the case in the denominator and makes the command exit nonzero.

This closed-book test measures calculation, recognition of assumptions and structured response formatting together. Most sectors have only one example. For a checkpoint decision, also collect unseen problems from domain reviewers, split by source and problem family, and keep reference solutions out of every training stage. Review derivations, source accuracy and reproducibility separately for open-ended research work. Use the public starter for diagnosis and add a private holdout before estimating performance in a sector.
