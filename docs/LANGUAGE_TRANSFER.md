# Training Medha on an open language model

This experiment puts a small trainable update inside Medha's native 24-layer transformer. It uses the [Apache-2.0 Qwen2.5-0.5B-Instruct checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) as its frozen base. Qwen supplies the underlying language ability. Medha supplies the native implementation, training examples, learned update and evaluation. The from-scratch research models and existing default deployment stay unchanged.

## Reproduce the experiment

Use Python 3.11, a little-endian CPU, about 1 GB of storage for the original files and several GB of free RAM. Run these commands at the repository root. Choose a new output directory for each run.

```bash
python -m pip install -r backend/requirements-dev.txt
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
export PYTHONPATH=backend:.
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
base="$PWD/medha_local_llm/checkpoints/qwen"
out="$PWD/reports/language"
python -m medha_local_llm.fetch_language_base --out "$base"
python -m medha_local_llm.train_language --base "$base" --out "$out"
```

Only the explicit setup command retrieves model files. Both setup and the native loader check file sizes and SHA-256 against the pinned revision. Inference, training and scoring run offline. No remote model code executes. The built-in tokenizer implements the text chat template for system, user and assistant roles. This importer supports one fixed weight layout and a 4,096-token context including the reply.

The **Medha language transfer** workflow repeats the experiment on standard GitHub-hosted CPU runners. Its `medha-language` artifact retains the trained adapter and report for 14 days. To use those instead of retraining, extract them into the empty `$out` directory after fetching the base. Obtain the adapter digest from a trusted run and verify it against the downloaded file. Preserve the report with the weights, including the revision and dataset fingerprints.

## What the optimizer learns

- All 494,032,768 base parameters stay frozen. Rank 16 adds 92,160 trainable weights to the last feed-forward down projection. Its update starts at zero and merges into the projection for inference. The installed base files stay unchanged.
- The trainer caches the frozen activations and residual for each supervised position. It optimizes full-vocabulary next-token cross entropy for the final assistant reply and its stop token. The tests compare gradients with a complete forward pass. Earlier messages and padding carry no target loss.
- Seed 7483, AdamW, 32 target positions per step and 320 steps by default. Development loss selects the checkpoint, including the step-zero baseline. Training stops without exporting weights if no checkpoint improves on that baseline.
- The generator uses 280 original synthetic instructions, 56 development examples and 64 test examples. Each split has distinct sample identities. Test prompts change the wording. The same four task families appear in each split. No customer conversations, uploads or general benchmark examples enter optimization.
- `report.json` records the loss curve, selected step, dataset fingerprints, held-out answer loss and greedy exact answers before and after reloading the update. A 48-token reply without a stop token fails. Code scoring here checks exact formatting of short multiplier functions. Conversation scoring tests a final answer after scripted history. Evidence scoring tests reading supplied measurements and citing their record numbers, including absent measurements.

### First experiment and follow-up

The first CPU run used `--curriculum 1 --steps 160` with 160 training examples and 32 development examples. Average held-out answer loss fell from 0.7403 to 0.0946. In 64 greedy completions, exact answers rose from 8 to 47, including 16/16 code strings, 16/16 event labels, 14/16 recalled tags and just 1/16 cited readings. The remaining readings included six wrong values, five missing abstentions and four citation or formatting errors.

That failure motivated curriculum 2. It adds 120 training and 24 development examples with varied query wording, source positions, signs, values and missing records. It starts again from the frozen base. All 16 test identities are new, including a fresh phrasing for measurement requests. Compare each adapter with the unmodified model on its own split. The two test sets have different examples.

## Load in the workspace

Use the same base revision for the adapter's entire lifetime. Install all three files together outside any upload directory. Run the following from the same shell to verify a local experiment.

```bash
export MEDHA_NATIVE_CHECKPOINT="$base/medha-language.pt"
cp -n "$out/medha-language.pt" "$MEDHA_NATIVE_CHECKPOINT"
export MEDHA_NATIVE_ADAPTER_SHA256=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["adapter_sha256"])' "$out/report.json")
echo "$MEDHA_NATIVE_ADAPTER_SHA256  $MEDHA_NATIVE_CHECKPOINT" | sha256sum -c -
python -m pytest -q backend/tests/native_language_acceptance.py
```

For an opt-in chat deployment set `MEDHA_AI_PROVIDER=native`, `MEDHA_MODEL_NAME=Medha`, `MEDHA_NATIVE_FORMAT=qwen_adapter`, `MEDHA_NATIVE_DEVICE=cpu`, and both variables above in the backend environment. For Compose, build with `MEDHA_INSTALL_NATIVE=true` and mount the base directory read-only into the backend. Set the checkpoint path to the path inside the container. The application checks the digest before loading the adapter with PyTorch's restricted weights loader. Each generated message records the adapter version. Keep model files and operator configuration out of Git.

## Check for regressions

With Docker available, prepare the same isolated workers used by the existing capability suite. The next command compares the original and adapted model on all 210 tasks. It keeps the original scoring rules, 512-token reply budget and entire multi-turn histories. It records where the model gained or lost correct answers, with no model replies in the published results.

```bash
docker pull python:3.11.18-slim-bookworm
docker pull node:24.22.3-bookworm-slim
python -m evals.capability.language --checkpoint "$MEDHA_NATIVE_CHECKPOINT" \
  --sha256 "$MEDHA_NATIVE_ADAPTER_SHA256" --out "$out/comparison.json"
```

In CI, eight workers split the same bank by position. The summary rejects missing tasks, duplicates, provider exceptions and inconsistent adapter digests. The workflow's green check means the comparison completed. It grants no release approval. The safety regex score needs human review, and narrow synthetic gains cannot establish broad research, coding or conversational capability. The existing served-model release gate still applies.
