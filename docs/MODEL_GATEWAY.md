# Opt-in model gateway

The existing chat/native interfaces remain available. Agent calls use the new
gateway only when `MEDHA_AGENT_ENABLED=true`. Frontier additionally requires
`MEDHA_FRONTIER_ENABLED=true` and an owner allowance that permits that tier.
No model or paid provider is selected or enabled automatically.

## Operator setup

Use the existing Python environment and apply migrations. Commands from the repo
root need `PYTHONPATH=backend`; equivalently run modules from `backend/` with the
same activated environment.

1. Copy `backend/app/gateway/profiles.example.json` to a private configuration file.
   Select the endpoint and model yourself, verify its context/tool/stream limits,
   enter current prices per million tokens, choose a tier, and deliberately enable
   it. The example is disabled and contains a placeholder model name.
2. A profile's `api_key_env` contains only an environment variable **name**. Inject
   its credential value into the worker environment. Never put values in this JSON.
3. Load reviewed profiles without making network requests:

   ```sh
   PYTHONPATH=backend python -m app.gateway.seed --config /private/profiles.json
   ```

4. Set deliberate `MEDHA_AGENT_DAILY_TOKENS`, `MEDHA_AGENT_DAILY_COST_USD`,
   `MEDHA_AGENT_GLOBAL_DAILY_TOKENS` and `MEDHA_AGENT_GLOBAL_DAILY_COST_USD` limits.
   They default to zero. `user_model_allowances` can narrow profile IDs, choose a
   preferred profile, set an allowed tier and override per-owner daily budgets.
   There is intentionally no ordinary-user endpoint for granting these allowances.
5. For a real check, use an existing consenting owner's ID:

   ```sh
   export MEDHA_AGENT_SMOKE_USER_ID=<owner-id>
   PYTHONPATH=backend python -m app.gateway.smoke --profile <profile-id>
   ```

   This sends a fixed short prompt and consumes the configured budgets. It reports
   transport/usage status without printing response text. It does not evaluate
   intelligence. **Live provider smoke: PENDING OWNER RUN.**

The authenticated catalogue adds `gateway.profiles` when enabled. Legacy
`models[]` IDs remain unchanged. `POST /api/models/verify?profile_id=<id>` checks
local configuration only; its `live_verified` and `capability_evaluated` values
remain false. Without `profile_id`, native checkpoint verification is unchanged.

## Routing and accounting

Chat/summaries prefer cheap, code/research standard, planning/verification frontier
within the owner's allowance and deployment flags. Explicit choices cannot exceed
permissions. Eligible fallbacks descend through the allowed tier. Unknown or
disabled profiles, unsupported tool use and insufficient context fail closed.

Timeout, 429 and server failures may fall back with bounded backoff. Once content
or a tool call is visible, errors preserve the partial answer and terminate; they
never concatenate an unrelated fallback answer. The per-profile circuit breaker
is worker-local; the spending counters are database-wide across workers.

Every actual attempt reserves input/output tokens and estimated cost at run,
owner/day and global/day levels before transport starts. Rejected reservations
record `budget_exhausted` without charge. Known successful usage settles the
reservation. Unknown/incomplete/cancelled usage conservatively consumes at least
the reservation. Reported overruns are recorded honestly and stop further work.
Reservations left by a crash remain reserved until reconciliation; they cannot
silently become free retries. Quota days use UTC. Existing counters can tighten
but cannot be widened by subsequent request arguments.

These are estimated costs from operator-configured prices, not a replacement for
provider billing limits. Counts without provider usage remain explicitly unknown;
accounting quality is reported. SQLite/PostgreSQL use eight-decimal currency units.
Per-scope quotas are bounded to 10^12 tokens and USD 1,000,000; prices to USD
1,000,000 per million tokens; a call's token reservation to 2^31−1. Reservations
round costs up and quota amounts down.

## Verification boundaries

Adapters use the existing pinned httpx dependency. Official documentation and
recorded synthetic fixtures establish the supported protocol contracts; no live
credential is needed in tests. See `PROVIDER_CONTRACTS.md` for the documents read,
supported event mappings and limitations. Current configuration inspection is not
a live check, and fixture success is not a model-quality result.

No new dependency, network test, model weight, paid service or production data
migration is introduced. PostgreSQL execution is a CI/owner gate distinct from
local SQLite transaction tests.
