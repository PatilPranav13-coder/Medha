"""Offline checks of the publisher extraction and pinned replay contract."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from datasets.scientific_papers import fetch


KEY = "os-20-1-2024"
PARA = "The synthetic record contains an observational comparison of coastal temperature measurements. "
SAMPLE = (f'<article xmlns:xlink="http://www.w3.org/1999/xlink" xml:lang="en" article-type="research-article">'
          f'<front><article-meta><article-id pub-id-type="doi">10.5194/{KEY}</article-id>'
          '<title-group><article-title>Observing thermal change</article-title></title-group>'
          '<contrib-group><contrib contrib-type="author"><name><surname>Example</surname>'
          '<given-names>Jane</given-names></name><email>private@example.com</email></contrib></contrib-group>'
          f'<permissions><license><license-p><ext-link xlink:href="{fetch.LICENSE}">CC BY</ext-link>'
          f'</license-p></license></permissions><abstract><p>{PARA}First season.</p></abstract></article-meta></front>'
          f'<body><sec><p>{PARA}Second season.</p><p>{PARA}Third season.</p>'
          '<fig><caption><p>Third party figure.</p></caption></fig><p>Discard this equation: '
          '<inline-formula>x+1</inline-formula></p></sec></body></article>').encode()


class PublisherTests(unittest.TestCase):
    def test_keeps_per_paper_credit_and_excludes_embedded_separate_material(self):
        text, record = fetch.extract(KEY, SAMPLE)
        self.assertIn("Jane Example", record["attribution"])
        self.assertIn("First season", text.decode())
        self.assertNotIn("figure", text.decode())
        self.assertNotIn("equation", text.decode())
        self.assertNotIn("@", text.decode())

    def test_requires_matching_doi_license_and_named_authors(self):
        for damaged in (SAMPLE.replace(b"by/4.0", b"by-nc/4.0"), SAMPLE.replace(b"10.5194", b"10.0000"),
                        SAMPLE.replace(b'contrib-type="author"', b'contrib-type="editor"'),
                        SAMPLE.replace(b"<article ", b"<!ENTITY "),
                        SAMPLE.replace(b"<permissions>", b"<permissions><license/>")):
            with self.subTest(), self.assertRaises((ValueError, SyntaxError)):
                fetch.extract(KEY, damaged)
        with self.assertRaises(ValueError):
            fetch.urls("../../private")

    def test_changed_publisher_content_never_publishes_partial_output(self):
        _, row = fetch.extract(KEY, SAMPLE)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            lock = root / "lock.json"
            lock.write_text(json.dumps({"version": 1, "papers": [dict(row, split="train", family=KEY)]}))
            with patch.object(fetch, "download", return_value=SAMPLE + b" "), self.assertRaisesRegex(ValueError, "changed"):
                fetch.replay(lock, root / "out")
            self.assertFalse((root / "out").exists())
            with patch.object(fetch, "download", return_value=SAMPLE):
                fetch.replay(lock, root / "out", root / "cache")
            self.assertTrue((root / "out" / "sources.json").is_file())
            with patch.object(fetch, "download", side_effect=AssertionError("offline replay used network")):
                fetch.replay(lock, root / "replayed", root / "cache", offline=True)
                self.assertEqual((root / "replayed" / "sources.json").read_bytes(), (root / "out" / "sources.json").read_bytes())
                with self.assertRaisesRegex(ValueError, "Missing"):
                    fetch.replay(lock, root / "missing", root / "new-cache", offline=True)
