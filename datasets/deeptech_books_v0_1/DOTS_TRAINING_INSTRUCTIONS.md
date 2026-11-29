# Dots instructions — Medha deep-tech books

Prepare a training-ready corpus; do not launch a training job until a manifest and extraction report have been reviewed.

## Input
- `catalog.csv`
- PDFs downloaded into `downloads/`
- `manifest.json` with source, licence, attribution and SHA-256

## Validate
- Verify each PDF hash.
- Admit only approved rights statuses.
- Reject NC, ND, unknown, contradictory and unreviewed licences.
- Do not treat a book catalogue record as full text.

## Extract
- Parse born-digital PDFs with layout-aware extraction.
- Preserve chapter, section, page, equations, tables, captions, code listings and references.
- OCR only scanned pages; record confidence and page identifiers.
- Preserve source book and edition IDs in every extracted record.
- Remove corrupted or low-confidence passages.

## Prepare splits
- Deduplicate whole books, editions, chapters and passages.
- Split by whole source book / edition to prevent leakage.
- Keep evaluation books and answer keys separate.
- Keep licence metadata and attribution attached to every record.

## Training order
- Treat this as a domain corpus, not enough data to pretrain a one-trillion-parameter dense foundation model from scratch.
- For an existing validated checkpoint, evaluate continued pretraining / domain adaptation first.
- Build a separate SFT corpus from verified worked examples, code tasks, experimental design and tool-use traces.
- Measure before/after results on held-out physics, maths, AI, semiconductor, quantum, aerospace and software-engineering tasks.

## Report before training
Book count, total bytes, extracted token count by domain, rights counts, duplicate counts, OCR/extraction failures, split allocation by source book, and compute estimate.

Do not bypass licence gates, upload the full corpus publicly, change training settings, or launch costly GPU jobs without approval.
