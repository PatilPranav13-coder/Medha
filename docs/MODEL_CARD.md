# Medha model card

## Production brain

- **Provider family:** local OpenAI-compatible chat server, intended for Ollama.
- **Model, licence, source URL, quantisation:** **PENDING OWNER RUN**. The owner will select the exact model and quantisation after running `python -m evals.capability --brain openai_compat --model <tag> --out reports/<model>/` and reviewing licence terms on the model's source page.
- **Weights:** supplied and installed by the operator; the application does not download model weights.
- **Intended use:** research and coding assistance for students and engineers, with rule-routed web search and numbered source links when available.
- **Measured results:** **PENDING OWNER RUN**. Run the capability suite and serving benchmark on the selected production brain and target hardware; this repository run uses deterministic fixtures only.
- **Known limits:** no production-model quality or ChatGPT Nov 2022 parity result has been measured. Live provider behavior has not been verified from this build environment. Search can fail, miss sources, or return incomplete pages; the extractive path may be less fluent. Local models may be slow or unavailable on undersized hardware.

## Experimental from-scratch model

- **Architecture:** compact decoder-only Transformer with byte-level BPE, RoPE, RMSNorm, SwiGLU and grouped-query attention.
- **Weights and licence:** no launch checkpoint is supplied; no production licence applies to the architecture implementation itself beyond the repository's project terms.
- **Intended use:** education and model-training experiments only.
- **Known limits:** the previously described 2.7M-parameter toy trained on nine conversations is not suitable as the production assistant. It is not retrained or presented as a capable general-purpose model.

On 8 December 2026, a local signed-in engineering chat used the 337,632-parameter experimental checkpoint with a 320-token context. It used 70 input tokens and generated 36 output tokens. It gave an incorrect answer for the voltage across a 12-ohm resistor carrying 2 amperes (correct answer 24 V). Its saved answer had the checkpoint's version hash. A subsequent oversized question returned HTTP 422 and preserved both messages. This is one observed task on the experimental model. Production-model capability evaluation remains pending.

## Native 1B research track

The [Medha 1B runbook](MEDHA_1B_RESEARCH.md) defines a 1,006,751,232-parameter
random-initialization preset and a local pretraining pipeline. The parameter
count and a tiny CPU training/resume fixture have been verified. The full 1B
model has not been trained or validated, and this track does not select a
production model.

## Native 1T architecture design

The [Medha 1T design](MEDHA_1T_RESEARCH.md) has 1,001,103,584,256 unique dense
parameters verified on the metadata-only device. The distributed runtime has
small-scale CPU tests. Trained 1T weights, GPU qualification, and measured
coding or communication capability for this preset are pending.
