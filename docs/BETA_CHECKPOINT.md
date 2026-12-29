# 1 January 2027 public beta checkpoint

**The release is blocked at the 11 December owner-review and model-harness stop.** This review starts from `main` at `c40ae88` and applies the [launch-plan order and milestone stops](LAUNCH_PLAN.md) to the unified app. Keep `frontend/src`, `backend/app`, and the `backend/alembic` migration history as the product entry points. The standalone native model research and old SQLite launch app remain separate. [Baseline checks](https://github.com/PatilPranav13-coder/Medha/commit/c40ae8818e86ea1e34777df2c0dcb4c3cbda489d/checks)

## WP5–WP7 evidence

| Package | What this checkpoint verifies | What is still required |
|---|---|---|
| WP5 Search | Signed-in fixture tests exercise citation validation, private passage ownership, abstention, search fallback and deadlines. Private-observation questions require project evidence in all four chat modes, even when public search is enabled. | On staging, verify at least 95% citation validity, zero nonexistent sources, p95 within 12 seconds, and human-reviewed scientific correctness. Preserve case-level results and abstentions. |
| WP6 Capability | The existing 210-task harness has an explicit release gate. The command distinguishes an unavailable Docker worker from measured capability below the existing thresholds. Fixture runs verify the reporting and exit status. | Run the harness against the owner-selected self-hosted model and exact quantization on the target host. Review all required category scores and human samples. |
| WP7 Safety | Signed-in tests exercise policy before retrieval and model calls, replay exclusion of intercepted history, private-source ownership, and handling of untrusted quoted evidence. The Actions sandbox job exercises container controls. | Review results against the target deployment's configuration and verify the isolated worker boundary on that host before enabling tool execution for beta users. Complete the independent staging/security review before go/no-go. |

The published Research panel measured citation validity on 44 answerable questions and abstention on six unsupported controls after correction. It was sequential and used local extraction. Those measurements are useful for comparison with staging and do not establish the staged model's accuracy or capacity. [Research validation](VALIDATION.md)

The local checkpoint run passed 1,636 backend tests, 42 frontend tests, and 26 deterministic agent checks. Backend tests skipped 16 container-dependent cases. The capability unit suite passed 21 tests and skipped six Docker cases, which run on GitHub's prepared runner.

## Acceptance map

| Acceptance criterion | Working path on the baseline | Changes or release evidence needed |
|---|---|---|
| 1. Self-hosted instruction model | `services/ai.py` supports Ollama and OpenAI-compatible endpoints. `services/native_model.py` supports a separate native checkpoint. | Point the chat API at the selected private inference server. Record the model, quantization, artifact digest and runtime. Verify a nonempty signed-in reply, then run the capability and serving gates. |
| 2. Streaming and history | `api/conversations.py` persists full turns and streams replies. `services/model_context.py` budgets recent history and evidence. The browser consumes SSE. | [Conversation context](CONVERSATION_CONTEXT.md) adds an extractive selection and cited project passage references in migration `0023_conversation_context`. Verify recall of older facts, context limits and streaming on the selected model. |
| 3. Accounts and secure authentication | Free signup, versioned consent, revocable sessions and membership controls run through the canonical API and Next.js workspace. | Verify HTTPS cookies, origin checks, session revocation and tenant isolation on staging. Use the canonical PostgreSQL schema for signup, export and deletion rehearsals. |
| 4. User-controlled memory | Users can list, create, edit and remove memories. Retrieval is owner-scoped and uses typed memories, expiry and an optional embedding service. | Verify the reply-level memory counts on staging. Add source links and review of suggested facts before saving them. |
| 5. PDF, image, document and spreadsheet uploads | The project library retains supported private originals and previews. Project document ingestion indexes PDF, text, CSV and supported code. | Extend validated ingestion and browser previews to DOCX, workbooks, scanned pages and images. Add upload quotas and tenant-safe object storage. Check file validation, cross-account denial and deletion. |
| 6. Document Q&A with citations | Chat and reports use stored chunks, BM25 and compatible pgvector embeddings. The reader opens the exact owned passage. | Run citation and abstention cases against private originals on staging. Add Qdrant, reranking and page/region provenance for diagrams and tables, then compare retrieval quality and tenant isolation before switching reads. |
| 7. Web and scientific research | Research chat and Papers support [opt-in PubMed discovery](SCIENTIFIC_SEARCH.md), validated publication dates, catalogue type labels and saved citations. | Verify configured catalogues live, review scientific synthesis against original sources and complete the WP5 staging gates above. |
| 8. Coding and isolated Python | Code chat can generate code. The opt-in worker runs bounded Python in isolated containers. | Verify a complete run on the target worker with network and credentials isolated, resource limits enforced, and denial, cancellation and cleanup recorded. |
| 9. Agent planning and tracking | The opt-in harness uses persisted runs, approved tools, worker claims, cancellation, replay and verification records. | Test with the actual served model, permitted tools and separate worker pool. Verify recovery and that denied approvals never run a tool. |
| 10. Voice input and output | The workspace accepts text. | Add microphone consent and recording controls in the chat UI, self-hosted ASR and speech synthesis, cancellation and deletion of temporary audio. |
| 11. Image and diagram understanding | The library retains images and the reader opens original PDF pages. | Add vision/OCR ingestion, region-level citations and a mixed-media request path. Verify units, labels and abstention on unreadable diagrams. |
| 12. Engineering and materials | Engineering chat and Lab share a checked DC resistor solver. Lab also offers several deterministic calculations. | Add a sourced materials catalogue, property validation, unit-aware filtering and ranked alternatives. Test known rankings and infeasible requests. |
| 13. Simulation and optimization | Lab records input, assumptions and checks for decay and bounded sweeps. | Add constrained optimization with reference cases, persisted solver configuration and clear handling of infeasible inputs. |
| 14. Model routing and configuration | The Models page and gateway list configured models, readiness and usage. Agent profiles support routing and budgets. | Configure and verify separate chat, coding, vision, embedding, reranking and speech routes. Record provider identity, fallback behavior and results for each enabled route. |
| 15. Evaluation, monitoring and security | GitHub Actions exercises API and browser workflows, PostgreSQL, candidate isolation and production builds. The app has health probes, request IDs and audit records. | Provide staging HTTPS, monitoring, shared limits where required, durable storage, backup and restore, incident controls and human security review. Run the release gates against the deployed revision. |

Backend paths in the table are relative to `backend/app`. The [v1 integration map](V1_INTEGRATION.md) provides the component design and deployment measurements. GitHub Pages deploys the repository site. Public beta service evidence comes from the staged API, frontend, database, model and worker deployment.

## Owner review and model gate

The [installed native bundle](NATIVE_CHECKPOINT_EVAL.md) failed the local capability diagnostic. The release preflight also stopped at the unavailable Docker workers before contacting a server. The production gate remains **PENDING OWNER RUN**. The outstanding inputs are the approved checkpoint and quantization, private serving endpoint, target hardware and isolated worker with both pinned images.

On the target setup, use a fresh evidence directory and the selected model's served ID:

```sh
python -m evals.capability --release-gate --brain openai_compat --model "$MODEL_TAG" --out "$MODEL_REPORT_DIR"
python -m scripts.bench_serving --brain openai_compat --model "$MODEL_TAG" --out "$MODEL_REPORT_DIR/serving.json"
```

Both commands use the private model endpoint configured in `MEDHA_BRAIN_BASE_URL`. Retain the commit, model digest and quantization, hardware, concurrency, raw metrics and rated human samples. Record signed-in application latency separately. The [staging capacity procedure](CAPACITY.md) repeats the 50-user load test over HTTPS. The product readiness probe checks dependency health independently of those measurements.

## Next scheduled stops

- By **18 December**, complete WP8–WP9 after owner review at this checkpoint. Verify unified-app consent, export, deletion, retention and legal drafts, then deployment flags, monitoring, backup and restore. Complete P1 work that fits before feature freeze.
- On **25 December**, run the candidate gates on staging, preserve the evidence and stop for owner review.
- From **26–31 December**, fix release defects, verify the waitlist soft launch, then obtain the owner's go/no-go for 1 January. Treat open acceptance criteria and unmeasured production gates as release blockers unless the owner explicitly changes the beta scope.
