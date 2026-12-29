# Phase 3 — Approved scientific corpus

## Goal

Create a reproducible bridge between Medha's rights-aware book acquisition kit and its native tokenizer/training pipeline. This phase prepares auditable text records; it does not train a model or claim that a textbook corpus creates scientific capability.

## Pipeline

1. **Acquire** — use the bounded downloader and its per-book manifest. Do not bulk-download a discovery catalogue.
2. **Reconcile rights** — each manifest entry must match the checked catalogue record. Only records marked `approved` under the default CC BY 4.0 / CC0 policy proceed. Conditional share-alike, non-commercial, no-derivatives and unknown rights are held.
3. **Verify source bytes** — check safe relative paths, non-symlink files, PDF signature, byte count and SHA-256 from the acquisition manifest.
4. **Extract** — use pinned `pypdf` text extraction, preserving page numbers and source/book metadata. Encrypted, unreadable and low-text PDFs are quarantined. No OCR is implied.
5. **Assign splits** — deterministic seed-based assignment at the whole-book level. Pages inherit the book split. A small starter catalogue receives at least one validation book.
6. **Prepare** — feed train/validation JSONL to `medha_local_llm.prepare_1b`. It trains BPE on train only, checks recorded content hashes, deduplicates exact content globally and blocks known near-duplicate clusters crossing splits.
7. **Verify** — inspect the extraction and token manifests, review rejections, confirm source/licence attribution and keep the immutable dataset outside Git.

## Commands

```bash
python datasets/deeptech_books_v0_1/download_books.py --download --max-books 10 --max-total-mb 1500

python datasets/deeptech_books_v0_1/extract_books.py \
  --manifest datasets/deeptech_books_v0_1/downloads/manifest.json \
  --out datasets/deeptech_books_v0_1/downloads/extracted \
  --seed 42

python -m medha_local_llm.prepare_1b \
  --input datasets/deeptech_books_v0_1/downloads/extracted/pretraining_train.jsonl \
  --input datasets/deeptech_books_v0_1/downloads/extracted/pretraining_validation.jsonl \
  --out /path/outside/git/medha-books-tokenized \
  --vocab-size 32768
```

Install the project's pinned PDF dependency first with `python -m pip install -r backend/requirements.txt`.

## Required review outputs

- Acquisition manifest and original PDF SHA-256.
- Catalogue match and exact licence/attribution for every included title.
- Extraction manifest with accepted/rejected books, per-book emitted/omitted page counts, source hashes, text character counts and split assignments.
- `rejections.jsonl` with explicit reasons.
- Token manifest with tokenizer hash and train/validation token-stream hashes.
- Human sign-off on the rights status and corpus composition before any long training run.

## Data boundary

The book extractor only emits pretraining records. It does not create SFT, preference or test examples. Keep supervised data and sealed evaluation tasks in separate, independently reviewed datasets. This book-level validation split estimates held-out text prediction only; it is not a measure of research reasoning, coding quality or scientific accuracy.

## Known limitations

- No OCR; scanned pages and image-only material are not extracted.
- PDF table, equation, reading-order and figure fidelity need manual review. A technically parseable PDF is not automatically good scientific text.
- Exact deduplication runs in the existing token preparation stage. Near-duplicate protection requires upstream duplicate-cluster IDs; this phase does not claim semantic near-deduplication.
- Rights labels are operational catalogue decisions, not legal advice. Verify each edition, embedded content and intended commercial use.
- No full source-book corpus was downloaded or committed by this implementation. No GPU job, 1B training run or paid cloud resource was started.

## Acceptance gates

- Unit tests pass for provenance/hash checks, book-level split isolation, rights rejection, path traversal, encrypted/scanned PDFs and output immutability.
- Repository CI passes on the current Phase 3 commit.
- Owner acquires a small rights-cleared batch and manually reviews extraction quality before training.
- A tiny native CPU run verifies token-stream compatibility; a separate budgeted CUDA run must validate 1B training and recovery.
