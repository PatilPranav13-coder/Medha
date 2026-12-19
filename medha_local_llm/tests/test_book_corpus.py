import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from medha_local_llm import book_corpus


class FakePage:
    def __init__(self, text: str):
        self.text = text

    def extract_text(self):
        return self.text


class FakeReader:
    def __init__(self, path: str, strict: bool = True):
        self.is_encrypted = False
        book_id = Path(path).stem
        self.pages = [
            FakePage((f"{book_id} engineering principles and measured quantities. " * 12) + "cafe\u0301\n"),
            FakePage((f"{book_id} thermodynamics, energy balance and units. " * 12) + "\n"),
        ]


class EncryptedReader(FakeReader):
    def __init__(self, path: str, strict: bool = True):
        super().__init__(path, strict)
        self.is_encrypted = True


class BlankReader(FakeReader):
    def __init__(self, path: str, strict: bool = True):
        super().__init__(path, strict)
        self.pages = [FakePage(""), FakePage("   ")]


class BookCorpusTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.downloads = self.root / "downloads"
        self.downloads.mkdir()
        self.catalog = self.root / "catalog.csv"
        self.manifest_path = self.downloads / "manifest.json"
        self.output = self.root / "extracted"
        self.rows = [
            {
                "record_id": "BOOK-A", "title": "Applied Physics", "authors": "A. Author",
                "publisher": "Open Press", "domain_tags": "physics;engineering",
                "source_url": "https://books.example/a", "download_url": "",
                "license": "CC BY 4.0", "rights_status": "approved",
                "attribution_notes": "Attribute author and source.",
            },
            {
                "record_id": "BOOK-B", "title": "Electrical Systems", "authors": "B. Author",
                "publisher": "Open Press", "domain_tags": "electrical-engineering;signals",
                "source_url": "https://books.example/b", "download_url": "",
                "license": "CC0 1.0", "rights_status": "approved",
                "attribution_notes": "Public-domain dedication.",
            },
            {
                "record_id": "BOOK-C", "title": "Restricted Text", "authors": "C. Author",
                "publisher": "Closed Press", "domain_tags": "semiconductors",
                "source_url": "https://books.example/c", "download_url": "",
                "license": "CC BY-SA 4.0", "rights_status": "conditional_sharealike",
                "attribution_notes": "Separate review required.",
            },
        ]
        with self.catalog.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        books = []
        for row in self.rows:
            filename = f"{row['record_id']}.pdf"
            payload = b"%PDF-1.7\nfixture bytes for " + row["record_id"].encode("ascii")
            (self.downloads / filename).write_bytes(payload)
            books.append({
                **row, "file": f"downloads/{filename}", "file_size_bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "retrieved_at_utc": "2026-12-17T00:00:00+00:00",
            })
        self.books = books
        self.write_manifest(books)

    def write_manifest(self, books):
        self.manifest_path.write_text(json.dumps({
            "corpus": "Medha Deep-Tech Book Corpus",
            "version": "0.1.0",
            "books_downloaded": len(books),
            "books": books,
        }), encoding="utf-8")

    def build(self, reader=FakeReader):
        with patch.object(book_corpus, "PdfReader", side_effect=reader):
            return book_corpus.build_corpus(
                self.manifest_path, self.catalog, self.output,
                seed=42, validation_percent=5,
                min_page_chars=20, min_document_chars=100,
                min_page_coverage=0.2,
            )

    def read_rows(self, split):
        path = self.output / f"pretraining_{split}.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

    def test_extracts_pages_with_provenance_and_book_level_splits(self):
        report = self.build()
        self.assertEqual(report["books_accepted"], 2)
        self.assertEqual(report["books_rejected"], 1)
        self.assertEqual(report["split_policy"]["unit"], "whole_book")
        self.assertEqual(set(report["split_outputs"]), {"train", "validation"})
        rows = self.read_rows("train") + self.read_rows("validation")
        self.assertEqual(len(rows), 4)
        by_book = {}
        for record in rows:
            source = record["source_metadata"]["book_record_id"]
            by_book.setdefault(source, set()).add(record["dataset_split"])
            self.assertEqual(
                record["provenance"]["content_sha256"],
                hashlib.sha256(record["text"].encode("utf-8")).hexdigest(),
            )
            self.assertEqual(record["source_metadata"]["extraction_engine"], "pypdf")
            self.assertGreaterEqual(record["source_metadata"]["page_number"], 1)
            self.assertTrue(record["provenance"]["source_revision"].startswith("sha256:"))
        self.assertEqual(set(by_book), {"BOOK-A", "BOOK-B"})
        self.assertTrue(all(len(splits) == 1 for splits in by_book.values()))
        self.assertEqual(sum(1 for row in rows if row["provenance"]["usage_status"] == "approved_with_attribution"), 2)
        self.assertEqual(sum(1 for row in rows if row["provenance"]["usage_status"] == "approved"), 2)
        self.assertTrue(any("café" in row["text"] for row in rows))
        self.assertEqual(report["rejections"][0]["reason"], "rights_status_or_license_not_approved_for_training")

    def test_split_assignment_is_deterministic_and_keeps_books_whole(self):
        identifiers = ["A", "B", "C", "D", "E", "F", "G"]
        first = book_corpus.assign_book_splits(identifiers, seed=9, validation_percent=10)
        second = book_corpus.assign_book_splits(identifiers, seed=9, validation_percent=10)
        self.assertEqual(first, second)
        self.assertEqual(set(first.values()), {"train", "validation"})
        self.assertEqual(sum(value == "validation" for value in first.values()), 1)

    def test_rejects_pdf_that_does_not_match_download_hash(self):
        target = self.downloads / "BOOK-A.pdf"
        target.write_bytes(b"%PDF-1.7\nchanged content")
        with self.assertRaisesRegex(ValueError, "two distinct, approved"):
            self.build()
        self.assertFalse(self.output.exists())

    def test_quarantines_encrypted_pdf(self):
        with self.assertRaisesRegex(ValueError, "both train and validation"):
            self.build(reader=EncryptedReader)
        self.assertFalse(self.output.exists())

    def test_quarantines_scanned_or_textless_pdf(self):
        with self.assertRaisesRegex(ValueError, "both train and validation"):
            self.build(reader=BlankReader)
        self.assertFalse(self.output.exists())

    def test_rejects_unsafe_pdf_paths(self):
        self.books[0]["file"] = "../outside.pdf"
        self.write_manifest(self.books)
        with self.assertRaisesRegex(ValueError, "two distinct, approved"):
            self.build()
        self.assertFalse(self.output.exists())

    def test_refuses_to_overwrite_existing_corpus(self):
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, "must be new"):
            self.build()
