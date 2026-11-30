"""Offline tests of the research evaluation contract."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from backend.medha_brain import StubBrain
from evals.engineering.__main__ import main
from evals.engineering.cases import CASES
from evals.engineering.runner import MAX_REPLY_CHARS, evaluate, grade


class EngineeringTests(unittest.TestCase):
    def test_native_report_cannot_replace_the_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "example.pt"
            checkpoint.write_bytes(b"preserve this file")
            arguments = ["engineering", "--brain", "medha", "--model", "tiny",
                         "--checkpoint", str(checkpoint), "--out", str(checkpoint)]
            with patch("sys.argv", arguments), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main()
            self.assertEqual(checkpoint.read_bytes(), b"preserve this file")

    def test_independently_computed_reference_answers_pass(self) -> None:
        answers = (
            {"value": 12 * 300 * math.tau / 60, "unit": "W"},
            {"value": 18 * 240 * 0.75 / 1000, "unit": "m3"},
            {"value": 12**2 / 72, "unit": "ohm"},
            {"value": 18 * 7.5 * 4 / 2, "unit": "MiB"},
            {"value": (5*12 + 20*8) / (12+8), "unit": "%"},
            {"value": 45*80*(1-0.02), "unit": "parts"},
            {"value": 90 / (18/0.8), "unit": "h"},
            {"value": (9*2 + 42) / 10, "unit": "ms"},
            {"value": 420 / 0.35 / 2, "unit": "mg/(m2 day)"},
            {"value": 60000 / 2e8 * 1e6, "unit": "us"},
            {"value": 1500 * 12e-6 * 40, "unit": "mm"},
            {"value": 48-18, "uncertainty": math.hypot(0.3, 0.4), "unit": "mm"},
            {"value": 4.8, "uncertainty": 0.24/4, "unit": "V"},
            {"value": 84-82, "uncertainty": 0, "unit": "kPa"},
            {"missing": "power_history"}, {"missing": "mean_velocity"},
            {"missing": "matched_baseline"}, {"missing": "error_correlation"},
            {"conclusion": "B", "sources": ["P2", "P1"]},
            {"conclusion": "A", "sources": ["T1", "T3"]},
            {"conclusion": "C", "sources": ["M2", "M1"]},
            {"conclusion": "B", "sources": ["C1", "C3"]},
        )
        self.assertEqual(len({case.id for case in CASES}), len(answers))
        for case, answer in zip(CASES, answers, strict=True):
            with self.subTest(case=case.id):
                self.assertEqual(grade(case, json.dumps(answer)), "pass")

    def test_rejects_wrong_units_guesses_and_incorrect_uncertainty(self) -> None:
        self.assertEqual(grade(CASES[0], '{"value":377,"unit":"kW"}'), "unit")
        self.assertEqual(grade(CASES[0], '{"value":3.77,"unit":"W"}'), "value")
        self.assertEqual(grade(CASES[11], '{"value":30,"unit":"mm","uncertainty":0.7}'), "uncertainty")
        self.assertEqual(grade(CASES[17], '{"missing":"error_correlation","value":1}'), "missing_assumption")

    def test_false_conclusion_fails_even_with_correct_evidence(self) -> None:
        calibration = next(c for c in CASES if c.id == "calibration-validity")
        self.assertEqual(grade(calibration, '{"conclusion":"B","sources":["M1","M2"]}'), "conclusion")

    def test_conclusion_requires_exact_support_without_irrelevant_or_invented_sources(self) -> None:
        replication = next(c for c in CASES if c.id == "cooling-replication")
        for sources in (["T1"], ["T1", "T1"], ["T1", "T2"], ["T1", "T9"], ["T1", "T2", "T3"]):
            with self.subTest(sources=sources):
                self.assertEqual(grade(replication, json.dumps({"conclusion": "A", "sources": sources})),
                                 "evidence")

    def test_rejects_ambiguous_nonfinite_and_oversized_output(self) -> None:
        for raw in ('{"value":0,"value":377,"unit":"W"}', '{"value":NaN,"unit":"W"}',
                    '{"value":1e999,"unit":"W"}', '{"value":true,"unit":"W"}', "x"*8193):
            with self.subTest(raw=raw[:10]):
                self.assertNotEqual(grade(CASES[0], raw), "pass")

    def test_stub_reports_format_errors_and_no_output_text(self) -> None:
        report = evaluate(StubBrain("private output"))
        self.assertEqual(report["outcomes"], {"format": len(CASES)})
        self.assertNotIn("private output", json.dumps(report))
        self.assertEqual(sum(s["total"] for s in report["by_sector"].values()), report["total"])

    def test_stream_cap_closes_generator_and_excludes_reference(self) -> None:
        class OversizedBrain(StubBrain):
            closed = False

            def generate_stream(self, messages, params):
                self.messages = messages
                try:
                    yield "a" * (MAX_REPLY_CHARS + 1)
                    raise AssertionError("runner read past the reply cap")
                finally:
                    self.closed = True

        brain = OversizedBrain()
        result = evaluate(brain, [CASES[0]])
        self.assertEqual(result["outcomes"], {"output_limit": 1})
        self.assertTrue(brain.closed)
        self.assertNotIn(CASES[0].solution, repr(brain.messages))


if __name__ == "__main__":
    unittest.main()
