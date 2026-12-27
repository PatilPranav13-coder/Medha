"""The comparison gate must reject incomplete measurements and regressions."""
import io
import sys
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from scripts import compare_tokenizer_profiles as profiles


def measurement(count, size=65536, accuracy=1):
    return {"actual_size": size, "total": {"round_trip_accuracy": accuracy},
            "languages": {lang: {"files": 1, "characters": 1000, "tokens": count,
                                 "tokens_per_1000_chars": count} for lang in sorted(profiles.TARGETS)}}


class ProfileComparisonTests(unittest.TestCase):
    def test_rejects_underfilled_and_mismatched_measurements(self):
        self.assertEqual(profiles.SIZES, (32768, 65536, 131072))
        for invalid in (measurement(10, 65535), measurement(10, accuracy=0.9), {**measurement(10), "languages": {}}):
            with self.assertRaises(ValueError):
                profiles.compare(65536, measurement(10), invalid)

    def test_one_regression_fails_even_when_other_languages_improve(self):
        after = measurement(8)
        after["languages"]["ja"] = measurement(11)["languages"]["ja"]
        fixture = SimpleNamespace(training=[], heldout_sha256="same")
        with (patch.object(sys, "argv", ["compare", "manifest.json", "--sizes", "65536"]),
              patch.object(profiles, "load_corpus", return_value=fixture),
              patch.object(profiles, "evaluate", side_effect=[measurement(10), after]),
              redirect_stdout(io.StringIO()) as output):
            with self.assertRaisesRegex(SystemExit, "65536/ja"):
                profiles.main()
        self.assertIn("65536,ja,1,1000,10,11", output.getvalue())
