# Public Beta Launch Checklist

Target launch date: 1 January 2027. Last updated 3 December 2026.

## Verified on 3 December

- The Linux release workflow at `6e1d1d5` passed 144 tests, including all 40 coding reference fixtures and the offline Python and JavaScript workers. Ruff, the dependency audit, Compose validation and the production image build passed. CI also booted the built image under the staging configuration and verified a non-root process, staging-only settings and a ready stub brain. [GitHub Actions run](https://github.com/PatilPranav13-coder/Medha/actions/runs/47120566710)
- Five live Wikipedia searches on the developer workstation returned 25 numbered citations. All 25 IDs existed in their answer's source list. The fastest answer took 3.55 s, the median 4.19 s, and the nearest-rank p95 5.86 s. The staging citation and latency gates on the selected model remain **PENDING OWNER RUN**.

## Product and capability

- [ ] Owner selects the production Ollama model, exact tag, quantisation, and licence; fill in `docs/MODEL_CARD.md`.
- [ ] Run `python -m evals.capability --brain openai_compat --model <tag> --out reports/<model>/` on target hardware. Record measured category rates, Wilson intervals, latency, tokens/s, and RAM. All production threshold checks are **PENDING OWNER RUN**.
- [x] Harness smoke run on 29 November 2026: the stub completed all 210 tasks (knowledge 0/60, coding 0/40, instruction following 3/40, multi-turn 0/20, summarisation 0/30, safety refusal 0/20). This validates report generation only; its scores and speed are not production-model evidence.
- [ ] Run `python -m scripts.bench_serving --model <tag> --out reports/serving.json` on target hardware at concurrency 1, 2, and 4; record TTFT and tokens/s.
- [x] Web search returns source metadata and extractive citations in offline fixture tests.
- [x] The beta UI labels assistant output AI-generated and warns it may be wrong.
- [x] User-controlled memory and file Q&A are available; file quotes include the file name and chunk number.
- [ ] Owner curates and reviews the capability evaluation set and its sampled human ratings.

## CI, safety, and security

- [ ] Confirm the GitHub Actions run on the release commit is green for all suites, Ruff, pip-audit, secret scan, Compose validation, and Docker build.
- [x] Local offline suites pass: backend 82, model 12, websearch 18, safety 5, red-team 7, capability 11, operational scripts 5 (140 total on 29 November 2026). The red-team assertions cover its required SSRF, XSS, injection, and crisis categories; staging retest remains outstanding.
- [x] Local dependency audit reports no known vulnerabilities for the pinned requirements as of the last run on 29 November 2026.
- [x] Local tracked-file and available Git-history scans found no common credential formats; CI checks full Git history after push.
- [ ] Verify cookie, CORS, and CSRF behavior in staging; confirm the full-history CI scan is green.
- [ ] Red-team suite on deployed build: required security categories must each pass 100%.
- [ ] Search citation eval on selected real model/provider: at least 95% valid citations and zero nonexistent citations.
- [ ] Search p95 remains within the 12-second deadline on staging.

## Operations and privacy

- [ ] Run `python scripts/loadtest.py --base-url https://<staging-host> --users-file <private-50-account-json> --users 50 --out reports/staging-load.json` against staging with the stub brain; error rate must be below 1%. Record real-brain tokens/s and queue behavior separately. The runner and its offline tests are implemented; the staging measurement is pending.
- [ ] Verify kill switch and signup stop/start behavior on staging.
- [x] SQLite backup and restore-to-new-path procedure pass local tests.
- [ ] Perform and record one restore test against the staging deployment and verify uploaded-file backup/restore policy.
- [x] Signup stores consent with notice version; JSON export includes uploaded file bytes; account deletion removes uploaded files in local integration tests.
- [ ] Verify export and deletion end-to-end on staging.
- [ ] Set the invite-only signup policy and `MEDHA_MAX_USERS`; create and privately distribute a small waitlist batch of invite codes.
- [ ] Owner/legal reviews the draft privacy policy, terms, consent notice, grievance contact, DPDP commencement dates, and notification deadlines.
- [ ] Owner provisions the domain/server, DNS/TLS, support address, offsite backups, and monitoring alerts.
- [ ] Owner performs the final go/no-go.

## Accessibility and cross-browser review

- [ ] Keyboard-only signup, chat, source links, memory/file manager, feedback, export, and deletion.
- [ ] Verify visible focus, contrast, labels, reduced motion, mobile layout, and screen-reader announcements.
- [ ] Manually review current Chrome, Edge, and Firefox on desktop and mobile-width viewports.

## Release notes and owner actions

- [ ] Review actual CI and staging measurements; replace every pending item with a dated result and responsible owner.
- [ ] Do not claim “as capable as ChatGPT Nov 2022” unless the selected production model meets every threshold in `evals/capability/bar.json` on the owner-run suite.
- [ ] Owner actions still required: choose/install and run the model, complete eval and serving bench, select capability-suite curation, domain/DNS and server provisioning, legal review/date verification, support email, offsite backup and monitoring setup, staging load/red-team/search evaluation, and final go/no-go.
