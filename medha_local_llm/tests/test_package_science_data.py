"""Offline checks for an immutable native corpus bundle and private evaluation separation."""
from __future__ import annotations

import hashlib
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from medha_local_llm.package_science_data import package, reject_credentials
from medha_local_llm.prepare_1b import prepare
from medha_local_llm.science_corpus import build


class ScienceBundleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "sources.json"
        self.corpus = self.root / "records" / "corpus.jsonl"
        self.card = self.root / "records" / "manifest.json"
        self.data = self.root / "native"
        self.holdout = self.root / "private.jsonl"
        self.out = self.root / "upload.tar.gz"
        self.body = ("The cedar observatory recorded a carefully timestamped sequence of cloud positions "
                     "using a stationary camera above the valley. The staff measured repeatability on clear nights.")
        rows = []
        for name, split, body in (("cedar", "train", self.body),
                                  ("moss", "validation", "Survey quadrats contain moss at several elevations.")):
            raw = body.encode()
            (self.root / name).write_bytes(raw)
            rows.append({"id": name, "path": name, "sha256": hashlib.sha256(raw).hexdigest(),
                         "split": split, "family": name, "title": name.title(), "source_url": f"https://example.org/{name}",
                         "license": "CC-BY-4.0", "license_url": "https://example.org/rights",
                         "approved_for_training": True, "attribution": f"Publisher credits for {name}.",
                         "private_build_note": "unpublished-notes-sentinel"})
        self.source.write_text(json.dumps({"version": 1, "sources": rows}), encoding="utf-8")
        build(self.source, self.root, self.corpus.parent, variants=1)
        prepare(self.corpus, self.data, vocab_size=272, sample_bytes=4096)
        self.case = {"id": "sealed-7", "category": "physics", "family": "private-inverse-problem",
                     "prompt": "Interpret the private calibration trial.",
                     "evidence": [{"id": "E1", "text": "Synthetic study exhibit. Monitoring interval doubled."}],
                     "reference_answer": "Private cobalt reference answer.", "rubric": ["Explain variation"],
                     "checks": {"citations": ["E1"], "numbers": []}}
        self.set_case(self.case)

    def set_case(self, case: dict) -> None:
        self.holdout.write_text(json.dumps(case) + "\n", encoding="utf-8")

    def bundle(self, out: Path | None = None, **kw) -> dict:
        return package(self.data, self.corpus, self.card, self.source, [self.holdout], out or self.out,
                       required_vocab=kw.get("vocab", 272), sequence=kw.get("sequence", 32))

    def test_reproducible_allowlisted_archive_and_usable_streams(self):
        (self.data / "private.db").write_text("excluded from archive", encoding="utf-8")
        receipt = self.bundle()
        other = self.root / "same.tar.gz"
        self.assertEqual(receipt, self.bundle(other))
        self.assertEqual(self.out.read_bytes(), other.read_bytes())
        self.assertEqual(receipt["archive_sha256"], hashlib.sha256(self.out.read_bytes()).hexdigest())
        self.assertEqual(receipt["audited_cases"], 1)
        self.assertEqual(receipt["archive_bytes"], self.out.stat().st_size)
        with tarfile.open(self.out, "r:gz") as tar:
            self.assertEqual(set(tar.getnames()), {"bundle.json", "attribution/sources.json",
                             "attribution/corpus.json", "data/manifest.json", "data/tokenizer.json",
                             "data/train.bin", "data/validation.bin"})
            for entry in tar:
                self.assertTrue(entry.isfile())
                raw = tar.extractfile(entry).read()
                self.assertNotIn(b"private-inverse-problem", raw)
                self.assertNotIn(b"Private cobalt reference", raw)
                self.assertNotIn(b"unpublished-notes-sentinel", raw)
                if entry.name.startswith("data/"):
                    self.assertEqual(raw, (self.data / Path(entry.name).name).read_bytes())
                if entry.name == "bundle.json":
                    self.assertNotIn("audited_case_sets_canonical_sha256", json.loads(raw))
        with self.assertRaisesRegex(ValueError, "new archive"):
            self.bundle()

    def test_tampered_tokenizer_stream_or_manifest_rejected(self):
        for name in ("train.bin", "validation.bin", "tokenizer.json"):
            with self.subTest(name=name):
                path = self.data / name
                old = path.read_bytes()
                path.write_bytes(b"!" + old[1:])
                with self.assertRaises(ValueError):
                    self.bundle()
                self.assertFalse(self.out.exists())
                path.write_bytes(old)
        spec = json.loads((self.data / "manifest.json").read_bytes())
        changed = bytearray((self.data / "train.bin").read_bytes())
        changed[3] ^= 1
        (self.data / "train.bin").write_bytes(changed)
        spec["splits"]["train"]["sha256"] = hashlib.sha256(changed).hexdigest()
        (self.data / "manifest.json").write_text(json.dumps(spec), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "audited corpus"):
            self.bundle()
        self.assertFalse(self.out.exists())

    def test_target_shape_split_lengths_and_attribution_required(self):
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            self.bundle(vocab=32768)
        with self.assertRaisesRegex(ValueError, "context"):
            self.bundle(sequence=10**6)
        card = json.loads(self.card.read_bytes())
        card["sources"][0]["attribution"] = "Different author"
        self.card.write_text(json.dumps(card), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "attribution"):
            self.bundle()
        self.assertFalse(self.out.exists())

    def test_family_prompt_exhibit_and_answer_leaks_rejected(self):
        copied = " ".join(self.body.split()[2:14])
        for case in (dict(self.case, family="cedar"),
                     dict(self.case, prompt=f"New opening. {copied}."),
                     dict(self.case, evidence=[{"id": "E1", "text": copied}]),
                     dict(self.case, reference_answer=copied),
                     dict(self.case, reference_answer="a stationary camera above the valley")):
            with self.subTest(field=case):
                self.set_case(case)
                with self.assertRaisesRegex(ValueError, "[Hh]eld-out"):
                    self.bundle()
                self.assertFalse(self.out.exists())

    def test_original_course_and_publisher_receipt_provenance_checked(self):
        rows = [json.loads(line) for line in self.corpus.read_bytes().splitlines()]
        rows[-1]["provenance"]["usage_status"] = "hold"
        self.corpus.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.bundle()
        self.assertFalse(self.out.exists())

    def test_credential_formats_and_signed_source_urls_stay_off_the_cluster(self):
        with self.assertRaisesRegex(ValueError, "credential"):
            reject_credentials(b"fixture " + b"AKIA" + b"A" * 16)
        sources = json.loads(self.source.read_bytes())
        url = sources["sources"][0]["source_url"] + "?X-Amz-Signature=fixture-value"
        sources["sources"][0]["source_url"] = url
        self.source.write_text(json.dumps(sources), encoding="utf-8")
        card = json.loads(self.card.read_bytes())
        next(s for s in card["sources"] if s["id"] == "cedar")["source_url"] = url
        self.card.write_text(json.dumps(card), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "credentials"):
            self.bundle()
        self.assertFalse(self.out.exists())
