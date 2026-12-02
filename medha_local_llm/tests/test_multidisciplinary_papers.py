"""Offline version, rights, extraction, cache and split guards for the PMC paper release."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from datasets.multidisciplinary_papers.prepare import LICENSE, extract, prefix, replay, sha

ACC = "PMC123.1"
DOI = "10.1234/optics"
META = {"pmcid": "PMC123", "version": 1, "doi": DOI, "is_retracted": False, "is_pmc_openaccess": True,
        "is_manuscript": False, "license_code": "CC BY"}
TEXT = "".join(f"<p>Observation {i}. " + ("The independently calibrated instrument observed stable fringes. " * 12) + "</p>" for i in range(3))
XML = (f'<article article-type="research-article" xml:lang="en" xmlns:xlink="http://www.w3.org/1999/xlink">'
       f'<front><article-meta><article-id pub-id-type="doi">{DOI}</article-id>'
       f'<article-id pub-id-type="pmcid-ver">{ACC}</article-id><title-group><article-title>Optical measurement</article-title></title-group>'
       '<contrib-group><contrib contrib-type="author"><name><given-names>Ada</given-names><surname>Smith</surname></name></contrib></contrib-group>'
       f'<permissions><license xlink:href="{LICENSE}"/></permissions></article-meta></front><body>{TEXT}'
       '<fig><p>Excluded diagram</p></fig><p>Unsafe partial formula <sup>2</sup></p>'
       '<disp-quote><p>Quoted long block</p></disp-quote></body></article>').encode()


class OpenPaperTests(unittest.TestCase):
    def parse(self, xml: bytes = XML, **metadata) -> tuple[bytes, dict]:
        return extract(ACC, DOI, "physics", "train", json.dumps(META | metadata).encode(), xml)

    def test_attribution_and_third_party_removal(self) -> None:
        content, row = self.parse()
        self.assertIn(b"Observation 2", content)
        for text in (b"diagram", b"partial formula", b"Quoted"):
            self.assertNotIn(text, content)
        self.assertEqual(row["authors"], ["Ada Smith"])
        self.assertEqual(row["discipline"], "physics")
        self.assertIn("National Library of Medicine", row["attribution"])

    def test_fail_closed_on_permissions_retractions_version_and_identity(self) -> None:
        for override in ({"is_retracted": True}, {"is_pmc_openaccess": False}, {"is_manuscript": True},
                         {"license_code": "CC BY-NC"}, {"version": 2}, {"doi": "10.1234/x"}, {"pmcid": "PMC324"}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.parse(**override)
        for invalid in (XML.replace(LICENSE.encode(), b"https://creativecommons.org/licenses/by-nc/4.0/"),
                        XML.replace(b"<license xlink:", b'<license xlink:href="https://example.org/restricted"><ext-link xlink:').replace(
                            b'"/></permissions>', b'"/></license></permissions>'),
                        XML.replace(b"</permissions>", b"<license/></permissions>"),
                        XML.replace(b"research-article", b"retraction"), XML.replace(ACC.encode(), b"PMC123.2"),
                        b"<!ENTITY danger 'x'>" + XML, XML.replace(b'xml:lang="en"', b'xml:lang="de"'),
                        XML.replace(b'contrib-type="author"', b'contrib-type="editor"')):
            with self.assertRaises(ValueError):
                self.parse(invalid)
        for key in ("../PMC123.1", "https://outside.example", "PMC123.1?x"):
            with self.assertRaises(ValueError):
                prefix(key)

    def test_offline_replay_pins_metadata_xml_and_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch("datasets.multidisciplinary_papers.prepare.download", side_effect=AssertionError):
            base = Path(tmp)
            cache = base / "cache"
            cache.mkdir()
            meta = json.dumps(META).encode()
            row = dict(accession=ACC, doi=DOI, split="train", discipline="physics", metadata_sha256=sha(meta),
                       xml_sha256=sha(XML), sha256=self.parse()[1]["sha256"])
            lock = base / "lock.json"
            lock.write_text(json.dumps({"version": 1, "papers": [row]}))
            with self.assertRaises(ValueError):
                replay(lock, cache, base / "missing", True)
            (cache / (ACC + ".xml")).write_bytes(XML)
            (cache / (ACC + ".json")).write_bytes(meta)
            replay(lock, cache, base / "good", True)
            for key in ("metadata_sha256", "xml_sha256", "sha256", "discipline", "split"):
                lock.write_text(json.dumps({"version": 1, "papers": [row | {key: "invalid"}]}))
                with self.assertRaises(ValueError):
                    replay(lock, cache, base / "bad", True)
                self.assertFalse((base / "bad").exists())
            lock.write_text(json.dumps({"version": 1, "papers": [row, row | {"split": "validation"}]}))
            with self.assertRaises(ValueError):
                replay(lock, cache, base / "bad", True)
