# Medha Coding Data Pool — Engineering Specification

**Prepared:** 10 December 2026  
**Companion workbook:** `Medha_Coding_Data_Pool.xlsx`

## Purpose

Build one governed coding-data pool for Medha's native model and coding agent. The pool covers source-code pretraining, instruction/Q&A, debugging, tests, repository repair, agent trajectories, programming books/reference material, and defensive cybersecurity.

This is a unified data programme: all six coding skills and all source families belong in the same catalogue and ingestion architecture. It does **not** mean every source can be downloaded or trained on without review.

## Source catalogue entry points

| Source | Link | Intended use | Critical condition |
|---|---|---|---|
| NVIDIA OpenCodeInstruct | https://huggingface.co/datasets/nvidia/OpenCodeInstruct | Coding instruction, explanations, code generation | Dataset card reports 5M rows / 6.86 GB and CC BY 4.0; still validate generated answers/tests |
| The Stack / StarCoderData | https://huggingface.co/datasets/bigcode/starcoderdata | Source-code pretraining, issues, commits, notebooks | Gated access; original source licenses and dataset terms apply; preserve provenance and opt-outs |
| The Stack v1 overview | https://www.bigcode-project.org/docs/about/the-stack/ | Multilingual licensed-code source map | 358 languages per project page; use allowed maintained versions and source-level rights |
| The Stack v2 | https://huggingface.co/datasets/bigcode/the-stack-v2 | Very large multilingual code corpus | Gated terms; bulk access has additional Software Heritage/INRIA agreement conditions |
| CodeSearchNet | https://github.com/github/CodeSearchNet | Function understanding and code retrieval | Python, JavaScript, Ruby, Go, Java and PHP; preserve per-language `_licenses.pkl` and official splits |
| SWE-smith | https://huggingface.co/datasets/SWE-bench/SWE-smith | Real-repository issue repair and testing | Dataset card recommends language-specific variants; verify each card and underlying repository rights |
| SWE-smith language variants | https://huggingface.co/datasets?search=SWE-smith | Discover current language-specific task pools | Verify each dataset, environment and source-repository license independently |
| Stack Exchange dump | https://archive.org/details/stackexchange | Programming Q&A and debugging explanations | CC BY-SA terms vary by contribution date; preserve attribution and evaluate commercial compatibility |
| GitHub licensed repo search | https://github.com/search?q=license%3Amit&type=repositories | Curated source-code acquisition | Search filters are discovery only; inspect repository and file-level license notices |
| GitHub Licenses API | https://docs.github.com/en/rest/licenses/licenses | License metadata collection | API detection is not a legal guarantee or license grant |
| Free Programming Books | https://github.com/EbookFoundation/free-programming-books | Discover books and learning resources across languages | Index is CC BY 4.0; every linked book has its own license |
| NIST SARD / Juliet | https://samate.nist.gov/SARD/ | Defensive vulnerability examples and remediation | Review suite-specific rights; label vulnerable cases and execute only in isolation |
| OWASP Benchmark | https://owasp.org/projects/benchmark/ | Secure-code analysis evaluation | Isolated local test application; verify current repository license |
| OWASP Juice Shop | https://owasp.org/projects/juice-shop/ | Web security training environment | OWASP project page lists MIT; use only in an isolated lab |
| OWASP Cheat Sheet Series | https://cheatsheetseries.owasp.org/ | Secure implementation guidance | CC BY-SA 4.0; retain attribution and share-alike notices |
| SEI CERT standards | https://cmu-sei.github.io/secure-coding-standards/ | Secure coding rules for multiple languages | Verify site/repository rights before ingestion |
| MITRE CWE | https://cwe.mitre.org/data/downloads.html | Weakness taxonomy and labels | Preserve version and source information; check reuse policy |
| CIC-IDS2017 | https://www.unb.ca/cic/datasets/ids-2017.html | Defensive intrusion-detection tasks | Network-flow/PCAP data, not source code; cite source paper and verify reuse terms |
| PortSwigger Web Security Academy | https://portswigger.net/web-security | Human learning and legal practice labs | Free learning access does not grant bulk scraping/training/redistribution rights |

## Six coding skills to represent in the same corpus

1. **Code generation:** request/specification → implementation → executable tests and expected behavior.
2. **Code understanding:** repository/file/function → explanation, data flow, dependencies and architecture, grounded in file/line evidence.
3. **Debugging:** issue and failing reproduction → root cause → minimal patch → passing regression tests.
4. **Testing:** implementation/specification → unit, integration, boundary, negative, property and fuzz tests → actual test output.
5. **Repository engineering:** issue → repo navigation → plan → edits → build/test/static analysis → patch and verified report.
6. **Agentic coding:** plan → permissioned tool call → observation → interpretation → bounded retry → independent verification → final report.

Each task must be tagged by language, skill, difficulty, repository/project, source revision, test environment, execution result and rights status.

## Target language and format coverage

Initial coverage matrix: C, C++, C#, Python, Rust, Java, JavaScript, TypeScript, Go, Ruby, PHP, Swift, Kotlin, Scala, R, Julia, Lua, Perl, Haskell, OCaml, Elixir, Erlang, Clojure, F#, Dart, Objective-C, Bash/Shell, PowerShell, SQL, HTML, CSS, Solidity, x86/ARM Assembly, CUDA, Fortran, COBOL, Verilog/SystemVerilog, VHDL, Groovy, MATLAB/Octave, Protobuf, HCL/Terraform, YAML, JSON and TOML.

The Stack family has much broader language coverage than most instruction datasets. Do not imply that all languages have equal source volume or equivalent benchmark quality. Measure actual tokens, unique repositories, task counts and verified performance per language.

## Rights and safety rules

- Publicly visible is not the same as open-licensed. Free-to-read is not automatically free for commercial model training.
- Preserve the license at the repository **and file** level. Repository-level API detection is only a screening signal.
- Exclude no-license, unclear-rights, private/leaked, opted-out, secret-bearing and personal-data-bearing content.
- Keep books and docs with non-commercial or share-alike terms in a separate rights cohort. Example: Think Python is CC BY-NC 3.0; Think Java is CC BY-NC-SA 3.0; Eloquent JavaScript's prose is non-commercial licensed even though code examples may be MIT. Do not put these into a commercial training corpus without permission and review.
- The Free Programming Books index does not license the individual books linked from it.
- Hold HumanEval, MBPP, APPS, DS-1000 and SWE-bench Verified evaluation materials out of training unless a distinct, documented training use is explicitly approved. Maintain repository-level and near-duplicate contamination checks.
- The cybersecurity pool is defensive: vulnerability detection, safe remediation, secure defaults, code review, threat modeling and defensive traffic classification. Do not train the agent to operationalize real-world compromise or deployable malware. Intentionally vulnerable apps and test suites must run in isolated local sandboxes, never exposed publicly.

## Canonical acquisition architecture

```text
sources/
  registry/                 # approved source manifest, license snapshots, terms, versions
  raw/                      # immutable source downloads; never edit in place
  quarantine/               # rights, privacy, secrets, malware or quality exceptions
  normalized/                # parsed code/docs/issues/patches/tests
  deduplicated/              # exact + near-deduplicated records with lineage
  tasks/                     # six-skill instruction, repair, test and agent traces
  approved/                  # only rights-cleared, quality-passed training shards
  benchmarks/                # isolated held-out evaluation suites and hidden Medha tests
  books/                     # per-title and per-chapter rights metadata
  manifests/                 # immutable release manifests, checksums and data cards
```

Suggested process: discover → rights screen → download exact revision → hash and manifest → parse → scan secrets/PII/malware → quarantine → exact/near deduplicate → build tasks → compile/run tests → repository/time-based split → quality score → create immutable training shard → evaluate on held-out tasks → refresh opt-outs and rights.

## Canonical record fields

The workbook's **Record Schema** tab provides the extended field table. At minimum, every record should include:

```json
{
  "record_id": "stable-id",
  "record_type": "source_file|instruction|qa|bugfix|test|repo_task|trajectory|security_example|book_section",
  "language": "python",
  "skill": "generation|understanding|debugging|testing|repository_engineering|agentic_coding|secure_coding",
  "difficulty": "beginner|intermediate|advanced|expert",
  "prompt": "task text",
  "code_before": "optional source or buggy code",
  "code_after": "optional corrected/reference implementation",
  "tests": [],
  "execution_result": {},
  "repository_url": "https://github.com/owner/repo",
  "commit_sha": "immutable-source-revision",
  "file_path": "path/to/file",
  "license_spdx": "MIT",
  "license_url": "https://.../LICENSE",
  "source_dataset": "dataset-name@version",
  "content_sha256": "...",
  "pii_scan": "passed|quarantined|failed",
  "secret_scan": "passed|quarantined|failed",
  "opt_out_status": "clear|pending|excluded",
  "split": "train|validation|test|benchmark_holdout",
  "quality_score": 0.0,
  "data_version": "medha-code-v1"
}
```

## Verification requirements

- Compile with pinned compiler/runtime versions where applicable.
- Run unit and regression tests; capture stdout/stderr, exit code, timeouts and environment digest.
- Use static analysis and formatting/lint checks; test security fixes with regression cases.
- For repository patches, confirm patch applies to the recorded commit and that all required tests pass.
- For agent trajectories, store the actual tool result, not a model-written claim that the tool succeeded.
- Split by repository and near-duplicate group, not random file rows. Keep evaluation repositories and answer keys isolated.
- Keep human-reviewed reference answers for high-value scientific, security and systems tasks.

## Scale target: replace one trillion programs per language

“One trillion programs per language” is not a feasible or meaningful corpus target: a program has no fixed size, many snippets would be duplicates or malformed, and raw row count says nothing about rights, correctness or model capability. A better scorecard tracks:

- rights-cleared tokens by language and source cohort;
- unique repositories, projects, contributors and commit periods;
- verified task counts by each of the six skills and difficulty band;
- build/test pass rates and independent review rate;
- exact/near-duplicate and benchmark-contamination rates;
- secret/PII/opt-out rejection rates;
- benchmark performance and real repository task resolution.

Scale from small, fully reproducible shards to larger token budgets only when GPU/storage/network budget, data rights, corpus quality and held-out capability results justify it. A large parameter count or token count is not itself proof of coding ability.

## Suggested Medha integration point

Keep the data pool as a separate, versioned Model Lab asset. Add an ingestion manifest and deterministic preparation CLI, then have pretraining/SFT jobs consume only immutable `approved/` shards. Store data-card metadata alongside each checkpoint so Medha can trace model versions to training cohorts without copying raw source into the application database.
