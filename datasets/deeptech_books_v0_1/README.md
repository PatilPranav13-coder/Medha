# Nivaru Deep-Tech Book Corpus — v0.1

This **acquisition and extraction kit** tracks source rights. The 100,000-book archive remains a target. It contains a seed catalogue, a bounded downloader, licence controls, page-aware PDF text extraction, provenance manifests and instructions for the native Nivaru training workflow.

## Why this is not 100,000 books yet

The Open Textbook Library and DOAB are discovery services, not blanket permissions for every full-text item. Each work has its own licence and may contain third-party content. Only catalogue entries explicitly marked approved under the default CC BY 4.0 / CC0 policy are eligible for the extraction path.

## Seed scope

The initial catalogue prioritises textbooks and lab manuals in physics, electrical engineering, computer science, chemistry, nanoscience and fluid mechanics. Aerospace and quantum mechanics entries with share-alike licences remain conditional. Semiconductor-device and quantum chemistry titles with non-commercial terms remain on hold for the potentially commercial Medha training path.

## Acquire an approved batch

From the repository root, with Python 3.11 and the pinned project dependencies:

```bash
python -m pip install -r backend/requirements.txt
python datasets/deeptech_books_v0_1/download_books.py --dry-run
python datasets/deeptech_books_v0_1/download_books.py --download --max-books 10 --max-total-mb 1500
```

The downloader rechecks the source page for the declared licence, restricts download hosts, verifies the PDF signature, hashes files and writes `downloads/manifest.json`. Only CC BY 4.0 and CC0 catalogue entries marked approved are included by default. Conditional share-alike, non-commercial, no-derivatives and unclear records are not eligible for the native training corpus.

## Extract page-aware pretraining records

```bash
python datasets/deeptech_books_v0_1/extract_books.py \
  --manifest datasets/deeptech_books_v0_1/downloads/manifest.json \
  --out datasets/deeptech_books_v0_1/downloads/extracted \
  --seed 42
```

The extractor verifies the catalogue identity, rights status, PDF path, byte size, SHA-256 and PDF signature before parsing. It uses `pypdf` text extraction only—no OCR or remote service. Each page becomes one canonical pretraining record with the book title, authors, publisher, PDF hash, page number, exact licence, source URL and attribution. Books, not pages, are assigned to train or validation, so pages from the same book cannot cross splits. Exact duplicate pages within a book are omitted. Encrypted, textless, scanned or low-text books are quarantined and reported in `rejections.jsonl`.

Small seed catalogues are guaranteed at least one validation book. This is a source-level perplexity holdout, not a skills/capability benchmark. A held-out evaluation set must be curated separately and must never be passed to tokenization or training.

## Train the native tokenizer and prepare token streams

```bash
python -m medha_local_llm.prepare_1b \
  --input datasets/deeptech_books_v0_1/downloads/extracted/pretraining_train.jsonl \
  --input datasets/deeptech_books_v0_1/downloads/extracted/pretraining_validation.jsonl \
  --out /path/outside/git/medha-books-tokenized \
  --vocab-size 32768
```

The tokenizer is learned from the training split only. The preparation step verifies any supplied normalized-text SHA-256, exact-deduplicates across all supplied splits, rejects known near-duplicate clusters that cross splits, and emits hashed `train.bin`, `validation.bin`, `tokenizer.json` and `manifest.json`. Keep output corpora and training checkpoints outside Git.

A tiny CPU mechanics check can then use `--preset tiny --device cpu`; the 1B preset requires a budgeted CUDA run. See `docs/MEDHA_DISTRIBUTED_TRAINING.md` for the distributed 1B qualification gate.

## Important extraction limits

- PDFs and extracted corpus files are not committed to this repository.
- Digital text extraction does not guarantee correct reading order, table structure, equation fidelity or figure understanding. The manifest reports source and page lineage, not scientific correctness.
- Scanned/image-only pages are not OCR'd; they are skipped or can cause the book to be quarantined by the quality thresholds.
- A valid licence for the PDF does not automatically establish rights to every embedded figure or third-party item. Review the exact edition and its notices.
- Textbooks are primarily pretraining material. They are not automatically instruction-following, preference or evaluation examples.
- Validate calculations and scientific statements independently before creating supervised examples.

See `catalog.csv`, `LICENSE_POLICY.md`, `SOURCES.md` and `DOTS_TRAINING_INSTRUCTIONS.md`.
