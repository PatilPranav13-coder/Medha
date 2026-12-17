"""Build a licensed, page-aware scientific-text corpus from approved book PDFs.

This is a text-extraction pipeline, not OCR. Scanned/low-text PDFs are quarantined.
Every extracted page retains book-level provenance and the source split is assigned
once per book so pages from one work cannot cross train and validation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import tempfile
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import pypdf
from pypdf import PdfReader

PIPELINE_VERSION = "phase3-books-1.0.0"
MANIFEST_VERSION = "1.0.0"
ALLOWED_TRAINING_LICENSES = {"CC BY 4.0", "CC0", "CC0 1.0"}
MATH_CHARACTERS = set("=+-*/^_()[]{}<>∑∫√≈≤≥×÷±∂∇∞")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    return unicodedata.normalize("NFC", text).strip()


def _load_catalog(path: Path) -> dict[str, dict[str, str]]:
    required = {
        "record_id", "title", "authors", "publisher", "domain_tags", "source_url",
        "license", "rights_status", "attribution_notes",
    }
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            missing = sorted(required - set(reader.fieldnames or []))
            raise ValueError(f"Catalogue is missing required columns: {', '.join(missing)}")
        result: dict[str, dict[str, str]] = {}
        for line, row in enumerate(reader, 2):
            record_id = (row.get("record_id") or "").strip()
            if not record_id or record_id in result:
                raise ValueError(f"Catalogue row {line} has a missing or duplicate record_id.")
            result[record_id] = {key: (value or "").strip() for key, value in row.items() if key}
    return result


def assign_book_splits(
    record_ids: list[str], *, seed: int = 42, validation_percent: int = 2,
) -> dict[str, str]:
    """Assign complete source books to a deterministic train/validation split."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    if type(validation_percent) is not int or not 1 <= validation_percent <= 49:
        raise ValueError("validation_percent must be between 1 and 49.")
    if len(record_ids) < 2 or len(set(record_ids)) != len(record_ids):
        raise ValueError("At least two unique approved books are required for a held-out validation split.")
    ranked = sorted(
        record_ids,
        key=lambda record_id: hashlib.sha256(f"{seed}\0{record_id}".encode("utf-8")).hexdigest(),
    )
    validation_count = min(len(ranked) - 1, max(1, math.floor(len(ranked) * validation_percent / 100)))
    validation = set(ranked[:validation_count])
    return {record_id: ("validation" if record_id in validation else "train") for record_id in record_ids}


def _safe_pdf_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ValueError("missing PDF path in download manifest")
    posix = PurePosixPath(relative)
    if posix.is_absolute() or ".." in posix.parts or "\\" in relative:
        raise ValueError("PDF path is not a safe relative path")
    path = root / Path(*posix.parts)
    if path.is_symlink():
        raise ValueError("PDF symlinks are not accepted")
    resolved = path.resolve(strict=True)
    try:
        resolved.relative_to(root.resolve(strict=True))
    except ValueError as exc:
        raise ValueError("PDF path escapes the corpus directory") from exc
    if not resolved.is_file():
        raise ValueError("PDF path is not a regular file")
    return resolved


def _preflight_book(
    item: dict[str, Any], catalog: dict[str, dict[str, str]], root: Path, *,
    max_pdf_bytes: int,
) -> tuple[dict[str, Any], Path] | tuple[None, str]:
    record_id = item.get("record_id")
    if not isinstance(record_id, str) or not record_id.strip():
        return None, "missing_record_id"
    row = catalog.get(record_id)
    if row is None:
        return None, "record_not_in_catalogue"
    for key in ("title", "authors", "publisher", "source_url", "license", "rights_status"):
        if str(item.get(key, "")).strip() != row[key]:
            return None, f"download_manifest_catalogue_mismatch:{key}"
    license_name = row["license"].strip()
    if row["rights_status"] != "approved" or license_name not in ALLOWED_TRAINING_LICENSES:
        return None, "rights_status_or_license_not_approved_for_training"
    if not row["source_url"].startswith("https://"):
        return None, "source_url_must_be_https"
    if license_name == "CC BY 4.0" and not row["attribution_notes"]:
        return None, "attribution_required_but_missing"
    retrieved_at = item.get("retrieved_at_utc")
    if not isinstance(retrieved_at, str) or not retrieved_at.strip():
        return None, "missing_retrieval_timestamp"
    try:
        datetime.fromisoformat(retrieved_at.replace("Z", "+00:00"))
        pdf_path = _safe_pdf_path(root, str(item.get("file", "")))
        size = pdf_path.stat().st_size
        if size <= 0 or size > max_pdf_bytes:
            return None, "pdf_size_outside_allowed_range"
        expected_size = item.get("file_size_bytes")
        if type(expected_size) is not int or expected_size != size:
            return None, "pdf_size_does_not_match_download_manifest"
        expected_hash = item.get("sha256")
        if not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
            return None, "invalid_pdf_sha256_in_download_manifest"
        actual_hash = sha256_file(pdf_path)
        if actual_hash != expected_hash:
            return None, "pdf_sha256_mismatch"
        with pdf_path.open("rb") as stream:
            if stream.read(5) != b"%PDF-":
                return None, "pdf_signature_invalid"
    except (OSError, ValueError) as exc:
        return None, f"pdf_preflight_failed:{exc}"
    return {
        "record_id": record_id, "catalogue": row, "download": item,
        "pdf_sha256": actual_hash, "pdf_bytes": size,
    }, pdf_path


def _make_page_record(
    book: dict[str, Any], split: str, page_number: int,
    page_count: int, text: str, printable_ratio: float,
) -> dict[str, Any]:
    row = book["catalogue"]
    item = book["download"]
    content_hash = sha256_bytes(text.encode("utf-8"))
    license_name = row["license"]
    usage_status = "approved_with_attribution" if license_name == "CC BY 4.0" else "approved"
    attribution = (
        f"{row['title']}, by {row['authors']}, {row['publisher']}. "
        f"Source: {row['source_url']}. Licence: {license_name}. "
        f"{row['attribution_notes']}"
    )
    domains = sorted({tag.strip() for tag in row["domain_tags"].split(";") if tag.strip()})
    return {
        "schema_version": "1.0.0",
        "record_id": f"{book['record_id']}:page:{page_number:05d}",
        "text": text,
        "content_type": "text",
        "domain_tags": domains or ["science"],
        "language": "en",
        "dataset_split": split,
        "source_metadata": {
            "book_record_id": book["record_id"],
            "book_title": row["title"],
            "authors": row["authors"],
            "publisher": row["publisher"],
            "source_url": row["source_url"],
            "pdf_file": item["file"],
            "pdf_sha256": book["pdf_sha256"],
            "pdf_bytes": book["pdf_bytes"],
            "page_number": page_number,
            "page_count": page_count,
            "extraction_engine": "pypdf",
            "extraction_version": pypdf.__version__,
            "printable_character_ratio": round(printable_ratio, 6),
        },
        "provenance": {
            "source_dataset": "medha-deeptech-books-v0.1",
            "source_revision": f"sha256:{book['pdf_sha256']}",
            "source_config": None,
            "source_split": "approved_book_pdf",
            "source_record_id": f"{book['record_id']}:page:{page_number:05d}",
            "source_url": row["source_url"],
            "source_file": item["file"],
            "source_date": None,
            "declared_license": license_name,
            "underlying_license": license_name,
            "usage_status": usage_status,
            "content_sha256": content_hash,
            "duplicate_cluster_id": None,
            "transformation_version": PIPELINE_VERSION,
            "pipeline_version": PIPELINE_VERSION,
            "acquired_at": item.get("retrieved_at_utc"),
            "selection_seed": None,
            "source_metadata": {
                "catalogue_record_id": book["record_id"],
                "license_evidence_url": row["source_url"],
                "rights_basis": "catalogue status approved and exact licence rechecked on source page during acquisition",
            },
            "attribution_text": attribution if license_name == "CC BY 4.0" else None,
        },
    }


def _extract_book(
    book: dict[str, Any], split: str, *,
    min_page_chars: int, min_document_chars: int, min_page_coverage: float,
    max_pages: int, stage_path: Path,
) -> dict[str, Any]:
    reader = PdfReader(str(book["pdf_path"]), strict=True)
    if reader.is_encrypted:
        raise ValueError("encrypted_pdf")
    page_count = len(reader.pages)
    if page_count < 1 or page_count > max_pages:
        raise ValueError("page_count_outside_allowed_range")

    accepted = 0
    skipped_short = 0
    extracted_chars = 0
    seen_pages: set[str] = set()
    with stage_path.open("w", encoding="utf-8", newline="\n") as output:
        for index, page in enumerate(reader.pages, 1):
            raw = page.extract_text()
            text = normalize(raw or "")
            if not text:
                skipped_short += 1
                continue
            printable_ratio = sum(char.isprintable() or char.isspace() for char in text) / len(text)
            replacement_ratio = text.count("\ufffd") / len(text)
            if printable_ratio < 0.98 or replacement_ratio > 0.005:
                skipped_short += 1
                continue
            meaningful = sum(char.isalnum() or char in MATH_CHARACTERS for char in text)
            if len(text) < min_page_chars or meaningful < max(12, min_page_chars // 5):
                skipped_short += 1
                continue
            digest = sha256_bytes(text.encode("utf-8"))
            if digest in seen_pages:
                skipped_short += 1
                continue
            seen_pages.add(digest)
            record = _make_page_record(book, split, index, page_count, text, printable_ratio)
            output.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            accepted += 1
            extracted_chars += len(text)

    minimum_pages = max(1, math.ceil(page_count * min_page_coverage))
    if extracted_chars < min_document_chars or accepted < minimum_pages:
        raise ValueError(
            f"insufficient_extractable_text: chars={extracted_chars}, pages={accepted}/{page_count}"
        )
    return {
        "record_id": book["record_id"],
        "title": book["catalogue"]["title"],
        "split": split,
        "pdf_sha256": book["pdf_sha256"],
        "pages_total": page_count,
        "pages_emitted": accepted,
        "pages_skipped": skipped_short,
        "characters_emitted": extracted_chars,
        "licence": book["catalogue"]["license"],
        "output_sha256": sha256_file(stage_path),
    }


def build_corpus(
    manifest_path: Path, catalog_path: Path, output_dir: Path, *,
    seed: int = 42, validation_percent: int = 2,
    min_page_chars: int = 100, min_document_chars: int = 1500,
    min_page_coverage: float = 0.2, max_pdf_bytes: int = 250 * 1024 * 1024,
    max_pages: int = 2000,
) -> dict[str, Any]:
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError("Output directory must be new; refusing to overwrite corpus data.")
    if min_page_chars < 20 or min_document_chars < min_page_chars:
        raise ValueError("Text quality thresholds are invalid.")
    if not 0 < min_page_coverage <= 1:
        raise ValueError("min_page_coverage must be in (0, 1].")
    if max_pdf_bytes < 1024 or max_pages < 1:
        raise ValueError("PDF size and page limits must be positive.")
    manifest_path = manifest_path.expanduser().resolve(strict=True)
    catalog_path = catalog_path.expanduser().resolve(strict=True)
    manifest_bytes = manifest_path.read_bytes()
    download_manifest = json.loads(manifest_bytes)
    if not isinstance(download_manifest.get("books"), list):
        raise ValueError("Download manifest has no books array.")
    catalog = _load_catalog(catalog_path)
    root = manifest_path.parent.parent.resolve(strict=True)

    candidates: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_pdf_hashes: set[str] = set()
    for item in download_manifest["books"]:
        if not isinstance(item, dict):
            rejections.append({"record_id": None, "reason": "invalid_book_manifest_entry"})
            continue
        record_id = item.get("record_id")
        if record_id in seen_ids:
            rejections.append({"record_id": record_id, "reason": "duplicate_record_id"})
            continue
        if isinstance(record_id, str):
            seen_ids.add(record_id)
        book, result = _preflight_book(item, catalog, root, max_pdf_bytes=max_pdf_bytes)
        if book is None:
            rejections.append({"record_id": record_id, "reason": result})
            continue
        if book["pdf_sha256"] in seen_pdf_hashes:
            rejections.append({"record_id": record_id, "reason": "duplicate_pdf_content"})
            continue
        seen_pdf_hashes.add(book["pdf_sha256"])
        book["pdf_path"] = result
        candidates.append(book)
    if len(candidates) < 2:
        raise ValueError("At least two distinct, approved, intact source books are required for train/validation.")

    assignments = assign_book_splits(
        [book["record_id"] for book in candidates],
        seed=seed, validation_percent=validation_percent,
    )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".medha-phase3-", dir=output_dir.parent) as temp:
        stage = Path(temp) / "corpus"
        stage.mkdir()
        train_path = stage / "pretraining_train.jsonl"
        validation_path = stage / "pretraining_validation.jsonl"
        book_reports = []
        split_chars = Counter()
        split_records = Counter()
        with train_path.open("w", encoding="utf-8", newline="\n") as train, \
             validation_path.open("w", encoding="utf-8", newline="\n") as validation:
            streams = {"train": train, "validation": validation}
            for book in candidates:
                record_id = book["record_id"]
                split = assignments[record_id]
                per_book = Path(temp) / f"book-{hashlib.sha256(record_id.encode('utf-8')).hexdigest()}.jsonl"
                try:
                    report = _extract_book(
                        book, split, min_page_chars=min_page_chars,
                        min_document_chars=min_document_chars, min_page_coverage=min_page_coverage,
                        max_pages=max_pages, stage_path=per_book,
                    )
                    with per_book.open(encoding="utf-8") as extracted:
                        for line in extracted:
                            streams[split].write(line)
                            record = json.loads(line)
                            split_chars[split] += len(record["text"])
                            split_records[split] += 1
                    book_reports.append(report)
                except Exception as exc:
                    rejections.append({"record_id": record_id, "reason": f"extraction_rejected:{exc}"})
                finally:
                    per_book.unlink(missing_ok=True)
        if not split_records["train"] or not split_records["validation"]:
            raise ValueError(
                "Extraction did not produce both train and validation records; "
                "review source quality or acquire more approved books."
            )
        outputs = {}
        for split, path in (("train", train_path), ("validation", validation_path)):
            outputs[split] = {
                "file": path.name,
                "records": split_records[split],
                "characters": split_chars[split],
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        report = {
            "manifest_version": MANIFEST_VERSION,
            "corpus": "Medha Deep-Tech Book Corpus",
            "corpus_version": "0.1.0",
            "pipeline_version": PIPELINE_VERSION,
            "source_download_manifest_sha256": sha256_bytes(manifest_bytes),
            "catalogue_sha256": sha256_file(catalog_path),
            "seed": seed,
            "split_policy": {
                "unit": "whole_book",
                "validation_percent_target": validation_percent,
                "validation_books": sum(value == "validation" for value in assignments.values()),
                "train_books": sum(value == "train" for value in assignments.values()),
                "note": "Small catalogues receive at least one validation book; pages never cross their parent book split.",
            },
            "books_accepted": len(book_reports),
            "books_rejected": len(rejections),
            "books": book_reports,
            "rejections": rejections,
            "split_outputs": outputs,
            "extraction_limits": {
                "min_page_chars": min_page_chars,
                "min_document_chars": min_document_chars,
                "min_page_coverage": min_page_coverage,
                "max_pdf_bytes": max_pdf_bytes,
                "max_pages": max_pages,
            },
            "limitations": [
                "Text extraction only; no OCR is attempted.",
                "Scanned pages, image-only equations and figure content may be absent.",
                "PDF text extraction does not guarantee correct table, equation or reading order.",
                "Validation is a source-level perplexity holdout, not a capability benchmark.",
            ],
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        (stage / "rejections.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rejections),
            encoding="utf-8",
        )
        (stage / "manifest.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
        )
        stage.rename(output_dir)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="downloads/manifest.json from the approved downloader")
    parser.add_argument("--catalog", type=Path, default=Path(__file__).resolve().parents[1] /
                        "datasets" / "deeptech_books_v0_1" / "catalog.csv")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-percent", type=int, default=2)
    parser.add_argument("--min-page-chars", type=int, default=100)
    parser.add_argument("--min-document-chars", type=int, default=1500)
    parser.add_argument("--min-page-coverage", type=float, default=0.2)
    parser.add_argument("--max-pdf-bytes", type=int, default=250 * 1024 * 1024)
    parser.add_argument("--max-pages", type=int, default=2000)
    args = parser.parse_args(argv)
    report = build_corpus(
        args.manifest, args.catalog, args.out, seed=args.seed,
        validation_percent=args.validation_percent, min_page_chars=args.min_page_chars,
        min_document_chars=args.min_document_chars, min_page_coverage=args.min_page_coverage,
        max_pdf_bytes=args.max_pdf_bytes, max_pages=args.max_pages,
    )
    print(json.dumps({
        "output": str(args.out),
        "books_accepted": report["books_accepted"],
        "books_rejected": report["books_rejected"],
        "train_records": report["split_outputs"]["train"]["records"],
        "validation_records": report["split_outputs"]["validation"]["records"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
