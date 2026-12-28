# Nivaru full public launch

The release goal is a complete public product. People should be able to open Nivaru in a browser, create an account, and start a conversation without an invitation. Keep private workspaces invitation-only. OpenAI's November 2022 launch provides the public-access reference. [Introducing ChatGPT](https://openai.com/index/chatgpt/)

The original 1 January 2027 date remains a target. Public access requires a serving host, a signed-off launch candidate, and evidence from the existing milestone gates. For release status, use the canonical Next.js and FastAPI application and the [15-criterion acceptance map](BETA_CHECKPOINT.md).

## Define the Claude comparison before running it

Use Claude Opus 5.5 (`claude-opus-5-5`) for broad comparison and Claude Fable 5.2 (`claude-fable-5-2`) for demanding reasoning and sustained agent tasks. These are the roles Anthropic recommends as of 12 December 2026. Record the actual model ID and date and recheck the available lineup before making a current comparison. [Anthropic model overview](https://platform.claude.com/docs/en/about-claude/models/overview)

| Claim | Required evidence |
|---|---|
| Wins on the automated capability bank | Run the same 210 tasks on both served models at the same Git revision. Nivaru must meet its existing absolute thresholds, have a positive paired win with a one-sided exact p-value at most 0.05, and have no category with more losses than wins. |
| Gives better chat, coding, research or engineering answers | Freeze a separate held-out set and rubrics before collecting outputs. Use blind review for communication, reasoning and cited evidence, executable tests in isolated workers for coding, and independent numerical references for engineering. Publish results by workflow, including ties and failures. |
| Beats Claude across the product | Evaluate released user workflows with the same inputs and comparable instruction, time and tool budgets. Include file and image understanding, voice where applicable, persistent history, long task completion, latency, privacy and safety. Require reproducible wins across the scope of the claim. |

In the shared automated bank, a win means Nivaru passes a task Claude fails, and a loss means the reverse. Report the outcome even when the comparison is inconclusive. The current bank is public and includes related task variants, so treat the sign test as a screen and require the held-out comparison for any broader claim.

The [capability command](../evals/capability/README.md) records a fingerprint covering the tasks, instructions and request settings. Use the same `--provider-sampling-defaults` option for both runs when using Claude's OpenAI compatibility endpoint. Claude's newer models can reject explicit sampling parameters. Record the provider defaults, actual artifact, and inference settings for both endpoints. [Anthropic API compatibility](https://platform.claude.com/docs/en/api/openai-sdk)

## Release status

PR #45 established the automated gate and repository-level checks. The served-model run, Claude comparison and deployment verification are pending. The zero-spend constraint still applies. A GPU endpoint and authorized baseline access are not connected to the workspace. Keep WP8–WP9 at the [model-harness milestone stop](LAUNCH_PLAN.md#milestone-stops) until the real gate passes. A completed model comparison and the existing deployment gates are required before opening production signup.
