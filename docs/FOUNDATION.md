# Run a stronger foundation model in Medha

These opt-in profiles connect the signed-in workspace to a local Ollama service. Both are instruction models with 4-bit weights. No training, vendor inference API or paid account is required. Use a trusted host with enough RAM for the weights, context cache, application and operating system. CPU performance varies. The downloads require network access and local storage.

| Profile | Ollama tag | Approximate weight download | Model card |
|---|---|---:|---|
| `qwen3-4b` | `qwen3:4b-instruct` | 2.50 GB | [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) |
| `qwen25-7b` | `qwen2.5:7b` | 4.68 GB | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) |

The Apache-2.0 models come from Qwen. Medha supplies the application, model selection and evaluations. The [profile registry](../backend/app/core/foundation.py) pins the full Ollama manifest digest, including the chat template. Keep the model store private and allow only trusted operators to change tags. A registry lookup detects drift on an honest server. It cannot attest a compromised server or prevent a concurrent tag change.

## New local workspace

Use Python 3.11 or later. Start Ollama 0.40.18 on the loopback interface. If it already runs on port 11434, use that instance. To start a separate local process in a terminal on Linux or macOS, run the following command.

```sh
OLLAMA_NO_CLOUD=1 OLLAMA_HOST=127.0.0.1:11434 OLLAMA_CONTEXT_LENGTH=8192 ollama serve
```

On a busy CPU host, the server can start too many threads for the available CPU quota and miss the 120-second startup timeout. Try starting Ollama with `LLAMA_ARG_THREADS=1 LLAMA_ARG_THREADS_BATCH=1` before the command above and check the server log for the effective thread count. Measure interactive performance on the target machine before allowing other users to connect.

From the repository root, after installing the [workspace dependencies](WORKSPACE_SETUP.md), select one profile. The example uses the smaller download.

```sh
python -m scripts.foundation qwen3-4b --init-local
python -m alembic -c backend/alembic.ini upgrade head
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

The first command calls Ollama to download the model and creates a private local `.env` only if absent. A pre-existing file stays intact. The API checks the registry and generates a short startup response. In a separate terminal start the frontend using the [workspace instructions](WORKSPACE_SETUP.md). Sign in, select Chat and ask a follow-up question. Model selection also applies to the workspace's Code, Architecture and Engineering chat modes. Research synthesis and agent model profiles retain their own configuration.

## Existing installation

Keep a private backup of the current environment. For a standalone service run `python -m scripts.foundation qwen3-4b` on the inference host. For the included Docker Compose stack, first ensure the normal Compose environment is configured. Pull into its named volume with the following commands.

```sh
docker compose up -d ollama
python -m scripts.foundation qwen3-4b --compose
```

Use the same profile in the backend environment. The address below is for Compose. For a local process use `http://127.0.0.1:11434`. To try the larger model substitute `qwen25-7b` in both the pull command and the profile setting.

```dotenv
MEDHA_AI_PROVIDER=ollama
MEDHA_AI_BASE_URL=http://ollama:11434
MEDHA_FOUNDATION_PROFILE=qwen3-4b
MEDHA_MODEL_NAME=
MEDHA_MODELS=
MEDHA_MODEL_CONTEXT_TOKENS=8192
MEDHA_MAX_OUTPUT_TOKENS=512
MEDHA_REQUIRE_CHAT=true
```

Restart the API or run `docker compose up -d --build backend frontend`. Start a new conversation when switching models. A saved conversation can still reference its previous model. To roll back, restore the prior environment including its model names and provider, clear `MEDHA_FOUNDATION_PROFILE` and restart the API. This leaves conversations, model files and adapters intact.

A profile allows only its reviewed tag. Conflicting names or another provider stop configuration. The API checks the tag and digest before each generation, records the expected digest with completed replies and rejects incomplete or mismatched streams. The separate readiness probe at `GET /readyz` caches its answer briefly. A missing tag or changed digest must be investigated before serving traffic. Do not update the digest to bypass this check. Verify the new model and repeat the benchmark first.

## Reproduce the comparison

The [foundation workflow](../.github/workflows/foundation.yml) uses the same two Ollama profiles on separate CPU workers. It checks a signed-in two-turn chat via the workspace and verifies saved provenance. The 210-task comparison uses Ollama's OpenAI-compatible endpoint with the existing Medha scoring rules, temperature zero, top-p one and a 512-token reply budget. It isolates generated Python and JavaScript in the pinned Docker workers. The app's interactive temperature is 0.25, so app responses can differ from benchmark answers.

To run locally, prepare the [coding workers](../evals/capability/README.md) and install the backend test requirements. Use the same local server settings as above. The shell below assumes a fresh report directory and the repository root.

```sh
export PYTHONPATH=backend:.
export MEDHA_AI_PROVIDER=ollama MEDHA_AI_BASE_URL=http://127.0.0.1:11434
export MEDHA_MODEL_NAME="" MEDHA_MODELS="" MEDHA_MODEL_CONTEXT_TOKENS=8192
set -e
for profile in qwen3-4b qwen25-7b; do
  python -m scripts.foundation "$profile"
  MEDHA_CHECK_PROFILE="$profile" python -m pytest -q backend/tests/foundation_acceptance.py
  for index in 0 1 2 3; do
    MEDHA_FOUNDATION_PROFILE="$profile" python -m evals.capability.foundation --profile "$profile" --index "$index" --out reports/foundation/parts
  done
done
python -m evals.capability.foundation --aggregate reports/foundation/parts --out reports/foundation/results
```

The comparison requires all tasks, matching fingerprints and complete scores from the same model revision. Each model's `metrics.json` and `report.md` contain the existing category thresholds and the automated gate decision. `paired.json` compares the 4B candidate to the 7B baseline. A green workflow means measurement finished. It never promotes a model. The analysis excludes generated answers and human-review samples from published artifacts. Before a public rollout, review sample answers, check safety independently, and measure concurrency and latency on the actual deployment host. The [full served-model gate](../evals/capability/README.md) generates the private review CSV.
