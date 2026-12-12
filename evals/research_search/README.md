# Research search evaluation

This study sends fixed public questions through the signed-in workspace. Each question gets a fresh Research conversation with web sources enabled. The runner consumes the event stream, opens saved history, and checks that the stored answer, message ID and sources match the stream. An API error or incomplete stream remains in the denominator.

The primary panel contains 28 factual questions in seven disciplines, four publication requests and four requests for unavailable evidence. The separate transfer panel contains ten factual questions, two publication requests and two unavailable-evidence controls. Each case and its expected concepts are in `bank.py`.

## Run locally

Install the workspace's backend development requirements. Run from the repository root with internet access. Local mode migrates a fresh temporary SQLite database, registers a synthetic Free account and exercises the FastAPI application in-process. Search uses keyless public services. The compiler, model, embedding server and provider credentials are unnecessary for this run.

```sh
python -m evals.research_search --local --out reports/search/primary.json
python -m evals.research_search --local --panel transfer --out reports/search/transfer.json
```

## Run on staging

Set `MEDHA_EVAL_EMAIL` and `MEDHA_EVAL_PASSWORD` in the environment for a dedicated Free staging account. The runner creates conversations in this account and signs out at the end. Use the API origin served by the build under evaluation. Credentials travel over HTTPS or local loopback.

```sh
python -m evals.research_search --base-url https://staging.example.org --out reports/search/staging.json
```

Use `--check` for release measurements. The command writes both reports first and lists each failed check in the JSON `failed_checks` field and in Markdown. It fails on any of these conditions.

- A request fails, a stream ends incorrectly, or the saved answer, provider or sources disagree with the stream.
- Fewer than 95% of answerable requests include a substantive response with valid citations, or any reference is malformed or nonexistent.
- A cited extract cannot be matched to the saved evidence, or an unavailable-evidence control receives anything except a complete abstention with no sources.
- A timed request is missing or sequential p95 exceeds 12 seconds before rounding.

A passing panel still needs human scientific review. Check both panels on staging.

## Read the results

The JSON and Markdown files report counts, source hostnames, case IDs and elapsed times. The question bank is fingerprinted. The files omit account details, message bodies and source excerpts. Staging reviewers can open conversations titled `Search evaluation <case ID>` in the dedicated account to assess the answer in context.

- **Citation validity** requires at least one plain numeric reference, a saved HTTP or HTTPS link with a public-looking host for each reference, and agreement between the cited numbers and the saved source list. The denominator includes every answerable request. Markdown markers inside code or link labels do not count. The offline link check rejects local literals and malformed hosts. It does not resolve names or verify that pages are reachable.
- **Verbatim support** requires every quoted line to match a whole sentence or consecutive sentences in the saved passage. This prevents a partial match such as 50 V inside 150 V. A catalogue entry can support its own publication title. Read this count alongside citation coverage because abstentions do not enter the extract denominator.
- **Expected concepts** are case-insensitive patterns fixed in the question bank. A factual answer must pass its citation check and contain all required concepts. Every returned publication must be a catalogue record whose title matches its topic checks. Wording can cause a miss and a wrong explanation can still contain the expected words. Scientific correctness needs human review.
- **Abstention** counts unsupported controls that receive the app's explicit insufficient-evidence reply and an empty source list.
- **Latency** runs from chat submission through the end of the streamed response. It includes retrieval and generation and excludes login, conversation creation and the history verification read. Percentiles use nearest rank across timed requests. The staging load gate measures concurrent users in a separate run.

Automated tests exercise the scorer, stored-message checks and provider adapters with offline fixtures. Live measurements are an explicit operator action.
