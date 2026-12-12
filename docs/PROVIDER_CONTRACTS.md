# Gateway provider contracts

Official documentation was read on **29 November 2026**. The adapters are
documentation-aligned and tested against synthetic local contract fixtures. They
have **not** been validated against a live provider: **LIVE UNVERIFIED**. Fixtures
contain invented messages and IDs, no customer data, credentials or model outputs
claimed to be measurements.

## Supported boundary

`ProviderAdapter.stream(profile, request)` normalizes text and client function
tools into `text_delta`, `tool_call`, `usage`, `stop` and `error`. A profile without
streaming uses the same interface with a bounded JSON response. The gateway's
non-streaming convenience call consumes these events; there is no separate model
execution path. Adapter failures expose stable codes, retryability and optional
HTTP status only. No upstream error text or response body is included.

| Adapter | Request and response contract |
|---|---|
| `openai_compat` | Chat Completions messages and function tools; SSE argument fragments are accumulated by tool index. A finish reason and `[DONE]` are required. The optional final usage chunk uses prompt/completion token totals. |
| `openai_responses` | Messages become input items; assistant calls and tool outputs use `function_call` and `function_call_output` with stable call IDs. Function definitions are flattened. Text deltas are checked against the completed response; incomplete responses never release tool calls. `store=false` is explicit. |
| `anthropic_messages` | System/developer instructions become the system field. Calls/results become `tool_use`/`tool_result` blocks, merging consecutive same-role messages. API version `2026-10-21` and Bearer authentication follow current documentation. Cumulative usage is emitted once; total input includes cache-read and cache-creation tokens. |

The compatible adapter uses `max_tokens`, the broadly supported compatibility
parameter. OpenAI marks it deprecated for newer reasoning models; use the
Responses adapter for those models. Compatibility with any particular Ollama,
llama.cpp, vLLM or hosted deployment requires the owner's smoke check. API base
URLs normally end in `/v1`; a bare host receives `/v1` automatically. Custom path
prefixes are retained. No runtime endpoint discovery or credential probing occurs.

## Opaque reasoning continuity

Responses reasoning-model tool continuations need their completed reasoning items
alongside the visible function calls. The adapter requests
`include=["reasoning.encrypted_content"]` (accepted for compatibility even where
now returned by default). A terminal event may carry internal `provider_state`
with the provider, model and allowlisted output items in their original order.
Only opaque encrypted reasoning is retained; plaintext reasoning content and
summaries are excluded. The state is not a report, instruction or UI transcript.

`validated_provider_state(value, profile)` enforces provider/model identity, item
and role allowlists, unique call IDs and size bounds. An assistant history message
may carry this state. Its visible text and calls must agree with the state before
the adapter replays it instead of reconstructing that turn. The gateway/agent must
retain this internally; compaction or a changed prefix may reduce continuity, and
cross-provider/model state is never replayed. Live reasoning continuation remains
an owner validation gate.

## Safety and limitations

HTTP clients ignore environment proxies, reject redirects and credential-bearing
URLs, and use finite connect/read/wall-clock limits. Credentials are read from the
declared environment variable for the request header. Known credentials and common
credential patterns are removed from prompt bodies and emitted content, including
values split across text deltas. Streams, frames, text, function arguments and
function counts are bounded. Unknown or invalid function arguments remain data;
execution and schema/permission checks belong to the tool registry.

This boundary supports text and client function tools. Multimodal input, audio,
provider-hosted execution/search tools, vendor-managed agents, Azure-specific
authentication, Anthropic extended-thinking replay and server-side fallback
accounting are not implemented here. Anthropic keys must be scoped to their
workspace; organization-wide keys needing an additional workspace selector are
outside the current profile schema. The optional, default-off
`MEDHA_AGENT_PROMPT_CACHE_HINTS` setting sends Anthropic's documented top-level
`cache_control={"type":"ephemeral","ttl":"5m"}` field. The gateway reserves and
accounts at 1.25 times the configured input price for those requests, conservatively
treating all input as cache writes and assuming no read discount. No cache field
is sent to the other adapters. Stable prefix ordering is maintained by the context
assembler. Live cache behavior is unverified. Other provider-specific reasoning
charges must be reflected in the operator's conservative profile price allowance;
reported cost is an estimate.

## Official references

- [Chat Completions request](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
- [Chat streaming events](https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events)
- [Responses request](https://developers.openai.com/api/reference/resources/responses/methods/create)
- [Responses streaming events](https://developers.openai.com/api/reference/resources/responses/streaming-events)
- [OpenAI function calling](https://developers.openai.com/api/docs/guides/function-calling)
- [OpenAI reasoning continuity](https://developers.openai.com/api/docs/guides/reasoning)
- [Claude Messages request](https://platform.claude.com/docs/en/api/messages/create)
- [Claude streaming events](https://platform.claude.com/docs/en/build-with-claude/streaming)
- [Claude authentication](https://platform.claude.com/docs/en/api/overview)
- [Claude API versions](https://platform.claude.com/docs/en/api/versioning)
- [Claude tool definitions](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools)
- [Claude prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
- [Claude cache pricing](https://platform.claude.com/docs/en/about-claude/pricing)

## Owner gate

After choosing and enabling a profile, supplying its environment credential and
setting budgets, run from the backend directory:

```sh
python -m app.gateway.smoke --profile <id>
```

**PENDING OWNER RUN:** live text/tool/usage compatibility, tool continuation,
provider-side error behavior, actual invoices and real-model task quality. No
fixture result establishes any of those capabilities.
