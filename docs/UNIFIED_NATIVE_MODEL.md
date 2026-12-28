# One routed Nivaru model

The main workspace serves one native checkpoint called **Nivaru**. A learned router selects one decoder per question. Each decoder retains its original tensors, embedding width and BPE tokenizer. Routing happens before tokenization. The conversation, model ID, UI and session are shared.

| Component | Unique parameters in the research design |
| --- | ---: |
| 100M-class decoder | 100,682,496 |
| Existing 1B-class decoder | 1,006,751,232 |
| Existing 1T-class decoder | 1,001,103,584,256 |
| Prompt router | 3,075 |
| **Total** | **1,002,211,021,059** |

These counts come from constructing the actual modules on PyTorch's metadata-only device. One decoder and the router are active per question. BF16 storage for all the weights alone is 2,004,422,042,118 bytes. Training, serving capacity and accuracy at that scale remain unmeasured. Git contains no trained full-size bundle.

## Assemble existing weights

Use three native version-2 checkpoints. The research profile verifies the 100M, 1B and 1T preset configurations. To use smaller checkpoints, specify `--local-prototype`. An optional `--science-planner` file must match the SHA-256 of an included decoder. Its learned coefficients are packed into the same artifact.

```sh
python -m medha_local_llm.unified describe
python -m medha_local_llm.unified assemble --small small.pt --medium medium.pt --large large.pt --calibration routing-dev.jsonl --out medha.pt
python -m medha_local_llm.unified chat --checkpoint medha.pt "Your question"
```

Calibration takes either JSONL records with a `prompt` and an `expert` label (`small`, `medium`, or `large`), or `messages` ending with a reference assistant answer. In the second form it compares total negative log likelihood of the same complete reference, including EOS, across the decoders that can fit it. The lowest score supplies the training label. Cases that fit none are excluded and counted. Reference likelihood is a training signal. Measure answer correctness on separate data.

The assembler creates a new standalone file and refuses to overwrite an existing output. It memory-maps inputs and requires space for the complete output on a filesystem supporting hard links. Prototype-scale execution has been tested on CPU. A full-size run requires distributed checkpoint conversion, inference infrastructure and measured routing labels from appropriate hardware.

## Use the main workspace

Set `MEDHA_AI_PROVIDER=native`, `MEDHA_NATIVE_FORMAT=unified`, `MEDHA_NATIVE_CHECKPOINT` to the bundle, and `MEDHA_MODEL_NAME=Nivaru`. Advertise one model. The normal workspace and FastAPI service handle chat, login, sources and storage. For one browser origin, build the frontend with an empty `NEXT_PUBLIC_API_BASE_URL` and the trusted API origin in `MEDHA_INTERNAL_API_URL`.

The 9 December local prototype packaged three trained from-scratch decoders (127,680, 337,632 and 337,632 parameters), the 3,075-parameter router, and the paired calibrated science planner. On 205 development science records and 40 synthetic threshold classifications, the latest science decoder won all 205 science comparisons and the small classifier won all 40 classification comparisons. The intermediate decoder had zero wins. These are calibration results. General conversation and research quality need independent evaluation.

The installed checkpoint contains 1,346,628 learned parameters including 540,609 science-planner coefficients. In a signed-in test with a disposable database, the service saved three replies under one native model ID and checkpoint hash. It returned 72 counts/s for a detector reading of 76 counts/s with a background of 4 counts/s, returned POS for a score of 81 with cutoff 23, and abstained on “Explain transformers.” These examples exercise the installed model and persistence. A head-to-head capability evaluation remains outstanding.
