# Capacity planning

Run the main FastAPI app with one worker. The generation queue and rate limits live in that process. The default Compose deployment uses PostgreSQL. A second application worker would have its own capacity budget.

## Signed-in chat capacity

Personal Free signup accepts an email, password and the current consent notice. Private workspace membership requires a separate invitation. Registration capacity (`MEDHA_MAX_USERS`, default 100) counts accounts. It does not determine how many requests the inference server can run at once.

| Setting | Default | Purpose |
| --- | ---: | --- |
| `MEDHA_AUTH_REQUESTS_PER_IP_PER_MINUTE` | 10 | Shared budget for signup and login from one IP |
| `MEDHA_CHAT_REQUESTS_PER_IP_PER_MINUTE` | 120 | Aggregate chat budget for users sharing an IP |
| `MEDHA_CHAT_REQUESTS_PER_USER_PER_MINUTE` | 30 | Chat budget across a signed-in user's sessions |
| `MEDHA_MAX_CONCURRENT_GENERATIONS` | 1 | Simultaneous chat model calls |
| `MEDHA_MAX_QUEUED_GENERATIONS` | 4 | Additional requests that can wait for the model |
| `MEDHA_GENERATION_QUEUE_SECONDS` | 15 | Maximum time a request can wait for a slot |

Chat returns HTTP 429 when a request budget is exhausted and HTTP 503 when model capacity is exhausted. Both include `Retry-After` in seconds. Safety replies and cited excerpts can finish without a model slot. On overload, a rejected resend or regeneration preserves the existing conversation. Configure the ASGI server to trust only your reverse proxy when restoring client addresses.

Run these against disposable local accounts after installing the backend dependencies. The harness starts the actual API, migrates an empty SQLite database, registers a distinct Free account for each client and checks that each completed stream can be read back from its own conversation.

```sh
python scripts/loadtest.py --users 50 --scenario burst --out reports/capacity/burst.json
python scripts/loadtest.py --users 8 --scenario overload --out reports/capacity/overload.json
```

The burst profile reserves one active slot and 50 waiting places with a 120-second wait. The overload profile allows one active request and one waiting request. A separate loopback model returns a unique marker for each client and counts simultaneous calls. Signup and authentication are outside the timed burst. GitHub Actions repeats both scenarios on a disposable PostgreSQL database and uploads the JSON reports.

On 8 December 2026, the final local Windows/SQLite burst saved 50 of 50 replies with zero errors. The stub observed one active model call at a time. Median time to first token was 3.837 seconds and p95 was 6.657 seconds. Median completion was 3.855 seconds and p95 was 6.680 seconds. A development run earlier that day also saved all 50 replies, with p95 completion of 40.437 seconds. These timings include waiting for the single slot and vary with workstation load.

With eight clients in the overload profile, two replies were saved and six requests received HTTP 503 with `Retry-After: 1`. All six rejected conversations remained empty and the subsequent retry succeeded. Real-model speed and staging performance remain unmeasured.

### Repeat on owner staging

**PENDING OWNER RUN.** Start `python scripts/loadtest.py --serve-stub 9001` on a host reachable from the staging API over a private connection. Set the staging gateway to `openai-compatible`, point `MEDHA_AI_BASE_URL` at this stub and set `MEDHA_MODEL_NAME=medha-load-stub`. The stub binds to loopback. A containerized API must share its network namespace or reach it via a private tunnel. Give the API the same queue profile as the local burst run and allow at least 50 login and chat requests from the load client's IP in the measurement window.

Supply 50 dedicated Free accounts without workspace memberships in a private JSON file outside the repository. Each entry in the array has an `email` and a `password`. The command creates one new synthetic conversation per account. Use the staging API's HTTPS origin.

```sh
python scripts/loadtest.py --base-url "$STAGING_API_ORIGIN" --accounts "$PRIVATE_TEST_ACCOUNTS" --users 50 --scenario burst --out reports/capacity/staging.json
```

## Estimate memory before deployment

Use the exact quantized artifact and runtime that will serve beta traffic. A first-order weight estimate is:

`weight bytes ≈ parameter count × quantization bits ÷ 8`

Add runtime buffers, tokenizer/context memory, the operating system, and a key/value cache. For decoder models, a rough KV-cache estimate per active sequence is:

`2 × layers × context tokens × KV heads × head dimension × bytes per value`

Multiply the KV estimate by the number of simultaneously active sequences. Grouped-query attention uses the KV-head count rather than the query-head count. Treat these as estimates; allocator overhead, quantization format and runtime implementation change the measured total.

## Check a local Medha file

Use the repository root and the app and model dependencies. Pick a trusted local file and record its expected SHA-256 independently. The label supplied as `--model` is for display. The native loader reads `MEDHA_NATIVE_CHECKPOINT`. Use a fresh output folder for each invocation since a rejected run leaves prior files untouched.

```powershell
$env:MEDHA_NATIVE_CHECKPOINT = 'reports/medha-local-chat/medha-one.pt'
$env:MEDHA_NATIVE_FORMAT = 'unified'
$env:MEDHA_NATIVE_DEVICE = 'cpu'
$env:MEDHA_NATIVE_MAX_TOKENS = '64'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$sha = (Get-FileHash -Algorithm SHA256 -LiteralPath $env:MEDHA_NATIVE_CHECKPOINT).Hash.ToLowerInvariant()
$run = 'reports/native/' + [guid]::NewGuid().ToString('N')
python -m evals.capability --brain medha --model medha-one --checkpoint-sha256 $sha --out $run
python -m scripts.bench_serving --brain medha --model medha-one --checkpoint-sha256 $sha --out "$run/serving.json"
```

Compare `$sha` with the intended artifact before running. For a single decoder use `MEDHA_NATIVE_FORMAT=decoder`. For the stricter local gate, preinstall the pinned Python and Node images listed in CI and run the following command on the isolated worker.

```powershell
python -m evals.capability --brain medha --model medha-one --checkpoint-sha256 $sha --checkpoint-gate --out "$run/gated"
```

Both gates need all 210 tasks, both worker probes, zero errors and the thresholds in `evals/capability/bar.json`. Gate exit status 2 indicates blocked preflight or invalid checkpoint identity. Status 1 means the scored report failed. An ordinary diagnostic can finish with unscored tasks. Check `unscored`, per-task errors and `final_answers`. Keep `human_review.csv` private. It only includes transformations that produced an answer. Metrics omit the review text.

Use `python -m evals.capability.compare candidate/metrics.json baseline/metrics.json` on gated, scorable runs with matching fingerprints. Native comparisons require two distinct pinned files. Run the comparison at the source revision used to produce both reports. It checks the current bank fingerprint, every task ID and turn count, category rates recalculated from the rows and the thresholds behind any claimed pass. Reports are still operator-controlled data. Verify their provenance independently. The fingerprint includes the task bank, evaluation prompt, sampling and context settings, runtime sources and checkers. Preserve the source revision and hardware details too. An operator-supplied file digest identifies bytes. It does not authenticate the file's origin.

The native benchmark reuses chat's prompt budget, tokenizer and checked generation. It runs a fixed evaluation prompt without retrieval, tools, safety middleware or HTTP. It reports lost history, generated token IDs including stop IDs, and time to first visible text. Unified models can replace a whole draft before revealing the answer. The native lock serializes calls. Concurrent callers measure the resulting wait as well as generation. Evaluate the deployed service and signed-in application separately.

## Measure the target host

1. Install the chosen model and runtime on the actual staging host.
2. Set `MEDHA_BRAIN_PROVIDER=openai_compat`, `MEDHA_BRAIN_BASE_URL`, `MEDHA_BRAIN_MODEL`, and the API key only if the local service requires one.
3. Warm the service, then run `python -m scripts.bench_serving --model <tag> --out reports/serving.json`. This measures the model endpoint directly. The signed-in test above measures the application.
4. Record peak host RAM/VRAM, time to first token, tokens per second, errors and queue wait at concurrency 1, 2 and 4. Repeat with the longest expected context.
5. Choose `MEDHA_MAX_CONCURRENT_GENERATIONS`, `MEDHA_MAX_QUEUED_GENERATIONS`, queue timeout, output length and user cap from those observations. The beta defaults to one active generation and four waiting requests.

Production capability and capacity are `PENDING OWNER RUN` on target hardware. See the [local native measurements](NATIVE_CHECKPOINT_EVAL.md) for the experimental CPU bundle.
