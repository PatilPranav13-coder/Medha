"""Offline native-format, integrity and split-isolation checks for the research corpus."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from medha_local_llm.prepare_1b import prepare, records
from medha_local_llm.science_corpus import CHUNK, build, reviewed_sources, source_path, verified_chunks, worked_examples


class ScienceCorpusTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source_dir = self.root / "sources"
        self.source_dir.mkdir()
        self.manifest = self.root / "review.json"
        self.a = self.make("hess-28-1-2024", "train", "A river gauge records daily stage above the fixed datum. " * 8)
        self.b = self.make("orbit-test", "validation", "The observing program measures stellar color with two filters.")
        self.write(self.a, self.b)

    def make(self, name: str, split: str, body: str) -> dict:
        raw = body.encode("utf-8")
        (self.source_dir / (name + ".txt")).write_bytes(raw)
        return {"id": name, "family": name, "split": split, "path": name + ".txt",
                "sha256": hashlib.sha256(raw).hexdigest(), "title": name,
                "license": "CC-BY-4.0", "license_url": "https://example.org/fixture-license",
                "source_url": f"https://example.org/paper/{name}", "attribution": f"Fixture author of {name}",
                "approved_for_training": True}

    def write(self, *entries: dict) -> None:
        self.manifest.write_text(json.dumps({"version": 1, "sources": list(entries)}), encoding="utf-8")

    def test_reproducible_contents_and_native_tokenization(self):
        first = self.root / "first"
        report = build(self.manifest, self.source_dir, first)
        self.write(self.b, self.a)
        second = self.root / "second"
        self.assertEqual(report, build(self.manifest, self.source_dir, second))
        self.assertEqual((first / "corpus.jsonl").read_bytes(), (second / "corpus.jsonl").read_bytes())
        self.assertEqual((first / "manifest.json").read_bytes(), (second / "manifest.json").read_bytes())
        raw = (first / "corpus.jsonl").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), report["corpus_sha256"])
        self.assertEqual(list(records(first / "corpus.jsonl"))[0][0], self.a["id"] + "/000001")
        rows = [json.loads(line) for line in raw.splitlines()]
        self.assertEqual(report["documents"], {"train": 65, "validation": 25})
        self.assertEqual(rows[0]["provenance"]["attribution_text"], self.a["attribution"])
        self.assertEqual(rows[0]["provenance"]["source_revision"], self.a["sha256"])
        for row in rows:
            self.assertEqual(row["provenance"]["content_sha256"], hashlib.sha256(row["text"].encode()).hexdigest())
        prepared = prepare(first / "corpus.jsonl", self.root / "tokens", 272, 8192)
        self.assertEqual(prepared["vocab_size"], 272)
        self.assertGreater(prepared["splits"]["train"]["tokens"], 1000)

    def test_unapproved_missing_attribution_and_unsupported_rights_fail_closed(self):
        for field, wrong in (("approved_for_training", False), ("approved_for_training", 1),
                             ("license", "unknown"), ("attribution", ""), ("license_url", "file:///notice"),
                             ("source_url", "https://user:pass@example.org/")):
            with self.subTest(field=field, wrong=wrong):
                self.write(dict(self.a, **{field: wrong}), self.b)
                with self.assertRaises(ValueError):
                    build(self.manifest, self.source_dir, self.root / "bad")
                self.assertFalse((self.root / "bad").exists())

    def test_tampered_file_rejected_before_publication(self):
        path = self.source_dir / self.a["path"]
        path.write_bytes(path.read_bytes() + b" More text than approved.")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            build(self.manifest, self.source_dir, self.root / "out")
        self.assertFalse((self.root / "out").exists())

    def test_no_overwrite_on_retry_or_malformed_source(self):
        out = self.root / "out"
        build(self.manifest, self.source_dir, out, variants=0)
        old = (out / "corpus.jsonl").read_bytes()
        with self.assertRaisesRegex(ValueError, "new output"):
            build(self.manifest, self.source_dir, out)
        self.assertEqual((out / "corpus.jsonl").read_bytes(), old)
        raw = b"unreadable:\xff"
        (self.source_dir / self.a["path"]).write_bytes(raw)
        self.write(dict(self.a, sha256=hashlib.sha256(raw).hexdigest()), self.b)
        with self.assertRaises(UnicodeError):
            build(self.manifest, self.source_dir, self.root / "malformed")
        self.assertFalse((self.root / "malformed").exists())

    def test_manifests_cannot_ingest_evaluations_or_escape_source_root(self):
        folder = self.source_dir / "evals"
        folder.mkdir()
        (folder / "secret.txt").write_text("held-out adjudication", encoding="utf-8")
        for path in ("../review.json", "D:/outside.txt", "evals/secret.txt", "/outside.txt"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                source_path(self.source_dir, path)

    def test_disjoint_family_source_url_and_duplicate_documents(self):
        for field in ("family", "source_url", "id"):
            with self.subTest(field=field):
                self.write(self.a, dict(self.b, **{field: self.a[field]}))
                with self.assertRaisesRegex(ValueError, "Cross-split|Duplicate"):
                    build(self.manifest, self.source_dir, self.root / "bad", variants=0)
        duplicate = self.make("another", "train", (self.source_dir / self.a["path"]).read_text().upper())
        self.write(self.a, self.b, duplicate)
        with self.assertRaisesRegex(ValueError, "Duplicate normalized record"):
            build(self.manifest, self.source_dir, self.root / "bad", variants=0)

    def test_embedded_shared_passage_rejected_across_splits(self):
        copied = " ".join(f"point{i}" for i in range(39))
        self.write(self.make("journal-a", "train", "Independent prefix... " + copied + " distinct closing."),
                   self.make("journal-b", "validation", "Different opening words " + copied.upper() + " new end"))
        with self.assertRaisesRegex(ValueError, "Copied passage"):
            build(self.manifest, self.source_dir, self.root / "bad", variants=0)
        self.assertFalse((self.root / "bad").exists())

    def test_stream_long_utf8_file_in_bounded_chunks(self):
        # Cross many 64 KiB input blocks and include non-ASCII scientific notation.
        raw = "Calibration μm per detector pixel: λ changes linearly.\r\n" * 3000
        self.write(self.make("long-file", "train", raw))
        spec = reviewed_sources(self.manifest)[0]
        chunks = list(verified_chunks(source_path(self.source_dir, spec.path), spec))
        self.assertGreater(len(chunks), 25)
        self.assertTrue(all(0 < len(chunk) <= CHUNK for chunk in chunks))
        self.assertEqual(" ".join(raw.split()), " ".join(" ".join(chunks).split()))

    def test_examples_identify_synthetic_assumptions_and_checkable_derivations(self):
        examples = {family: text for _, family, text in worked_examples(2)}
        self.assertIn("500 − 12 × 10 = 380 counts", examples["aperture-photometry"])
        self.assertIn("76 counts/s", examples["aperture-photometry"])
        self.assertIn("22 milliarcseconds", examples["stellar-parallax"])
        self.assertIn("45.455 parsecs", examples["stellar-parallax"])
        self.assertIn("positive", examples["centered-difference"])
        self.assertIn("103 g and 105 g", examples["scale-quantization"])
