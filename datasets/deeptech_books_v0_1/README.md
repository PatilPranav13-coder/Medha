# Nivaru Deep-Tech Book Corpus — v0.1

This is a rights-aware **acquisition kit**, not a completed 100,000-book archive. It contains a curated seed catalogue, a bounded downloader, licensing rules, provenance requirements and instructions for the Nivaru training workflow.

## Why this is not 100,000 books yet

The Open Textbook Library lists about 1,915 books across all subjects. DOAB indexes more than 111,500 peer-reviewed open-access books, but that includes many disciplines outside deep tech and each book has its own licence. A record in a discovery catalogue is not blanket permission to download or train on the full text.

## Seed scope

The initial catalogue prioritises textbooks and lab manuals in physics, electrical engineering, computer science, chemistry, nanoscience and fluid mechanics. Aerospace and quantum mechanics entries with share-alike licences are separate and require review. A semiconductor-device textbook with a non-commercial licence is held out of the default training set.

## Build a local ZIP

Python 3.10+; standard library only.

Preview:
```bash
python download_books.py --dry-run
```

Acquire up to ten default-approved titles:
```bash
python download_books.py --download --max-books 10 --max-total-mb 1500
```

Only CC BY 4.0 and CC0 are included by default. After separate legal review, share-alike titles can be added:
```bash
python download_books.py --download --include-sharealike --max-books 10
```

Non-commercial, no-derivatives, unclear and multi-licence records are never downloaded by this starter tool. The script rechecks the source page, restricts download hosts, verifies the PDF signature, hashes files and writes a per-book provenance manifest. The ZIP is created under `dist/`.

## Important

- **This GitHub folder does not contain the book PDFs.** The prepared environment had no direct outbound file-download access, so I did not pretend to have downloaded files.
- Run the downloader in a machine or Dots environment with internet access. It will build the real book ZIP.
- PDFs need a separate extraction step before model training. Preserve chapters, equations, tables, figures, page numbers, attribution and source lineage.
- Textbooks are mainly pretraining / continued-pretraining material. They are not automatically supervised instruction data.
- Keep whole source books together when splitting train/validation/test. Do not leak the same textbook across splits.
- Do not add a large binary archive to normal Git history. GitHub recommends keeping repository size under 10 GB and blocks regular Git files above 100 MiB. Use a dataset host or object storage for the corpus and keep the immutable dataset revision in this repository.

See `catalog.csv`, `LICENSE_POLICY.md`, `SOURCES.md`, and `DOTS_TRAINING_INSTRUCTIONS.md`.
