"""Offline tests of the licensed-prose lock and immutable cache replay."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from datasets.research_methods import prepare


class MethodsTests(unittest.TestCase):
    def test_selected_prose_excludes_other_material(self) -> None:
        sample = b"Use a stable\nmeasurement protocol.\n\n```python\nprint(123)\n```\n"
        self.assertEqual(prepare.prose(sample, [[1, 2]]), b"Use a stable measurement protocol.\n")
        for ranges in ([[1, 9]], [[4, 6]], [[1, 2], [2, 2]], []):
            with self.assertRaises(ValueError):
                prepare.prose(sample, ranges)
        with self.assertRaises(ValueError):
            prepare.prose(b"Contact researcher@example.org for access.\n", [[1, 1]])

    def test_local_replay_verifies_permission_content_and_never_overwrites(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = root / "cache" / "example" / "episodes" / "training.md"
            doc.parent.mkdir(parents=True)
            doc.write_bytes(b"A lesson on reproducible research.\n> Excluded third-party quote.\n")
            license_path = root / "cache" / "example" / "LICENSE.md"
            notice = b"## Instructional Material\nCC BY 4.0\nCopyright (c) The Carpentries\nhttps://creativecommons.org/licenses/by/4.0/\n## Software\n"
            license_path.write_bytes(notice)
            entry = {"repository": "datacarpentry/example", "commit": "a"*40, "family": "example",
                     "license_sha256": prepare.digest(notice), "episodes": [
                         {"file": "training.md", "title": "Training", "sha256": prepare.digest(doc.read_bytes()), "ranges": [[1, 1]]}]}
            lock = root / "lock.json"
            lock.write_text(json.dumps({"version": 1, "curricula": [entry]}), encoding="utf-8")
            with patch.object(prepare, "LOCK", lock), patch.object(prepare, "urlopen", side_effect=AssertionError):
                a = prepare.prepare(root/"cache", root/"one")
                b = prepare.prepare(root/"cache", root/"two")
                self.assertEqual(a, b)
                source = a["sources"][0]
                self.assertIs(source["approved_for_training"], True)
                self.assertEqual(source["sha256"], prepare.digest((root/"one"/source["path"]).read_bytes()))
                with self.assertRaises(FileExistsError):
                    prepare.prepare(root/"cache", root/"one")
                doc.write_text("Changed upstream", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    prepare.prepare(root/"cache", root/"bad")
                self.assertFalse((root/"bad").exists())
                license_path.write_bytes(b"All rights reserved.")
                entry["license_sha256"] = prepare.digest(license_path.read_bytes())
                lock.write_text(json.dumps({"version": 1, "curricula": [entry]}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "rights evidence"):
                    prepare.prepare(root/"cache", root/"bad-rights")
                self.assertFalse((root/"bad-rights").exists())
