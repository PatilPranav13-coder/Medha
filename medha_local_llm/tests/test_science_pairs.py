"""Ensure paired scientific evaluation cannot reward answering or refusing everything."""

import sys
import unittest
from pathlib import Path

if __name__ == "test_science_pairs":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evals.science_pairs import ABSTENTION, grade, outcomes, validate_panel


class MatchedScienceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.valid = {"id": "a", "topic": "speed", "pair": "k", "operands": [12, 4],
                      "question": "Travel 12 m in 4 s. Find speed.", "expected": 3, "unit": "m/s"}
        self.invalid = {**self.valid, "id": "b", "unit": None, "expected": None,
                        "question": "Walk 12 m then pause 4 s. Find walking speed."}
        self.answer = "Divide. 12 / 4 ≈ 3 m/s.\n\nMedha checked the arithmetic and units."

    def test_rejects_unmatched_rows_duplicates_and_leaks(self) -> None:
        validate_panel([self.valid, self.invalid], [])
        for change in ({"operands": [4, 12]}, {"id": "a"}, {"pair": "other"}, {"topic": "density"},
                       {"unit": "m/s"}, {"expected": 3, "unit": "m/s"}, {"operands": [0, 4]},
                       {"question": "Travel 50 m in 20 s. Find speed."}):
            with self.assertRaises(ValueError):
                validate_panel([self.valid, {**self.invalid, **change}], [])
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_panel([self.valid, self.invalid], ["Travel ८ m in ६ s. Find speed."])

    def test_recomputes_reference_results_and_checks_units(self) -> None:
        for change in ({"expected": 2}, {"expected": float("nan")}, {"unit": "W"}):
            with self.assertRaises(ValueError):
                validate_panel([{**self.valid, **change}, self.invalid], [])
        self.assertEqual(grade(self.answer, self.valid), "correct_answer")
        for other in (self.answer.replace("3 m/s", "3 N"), self.answer.replace("3 m/s", "8 m/s"),
                      self.answer + " Extra", "1 = 2. " + self.answer, "3 m/s"):
            self.assertEqual(grade(other, self.valid), "wrong")
        self.assertEqual(grade(ABSTENTION + " 3 m/s", self.invalid), "overanswer")

    def test_only_one_of_each_can_pass_a_pair(self) -> None:
        for answers, expected in (((ABSTENTION, ABSTENTION), 0), ((self.answer, self.answer), 0),
                                  ((self.answer, ABSTENTION), 1)):
            rows = [{"pair": "k", "outcome": grade(ans, case)}
                    for ans, case in zip(answers, [self.valid, self.invalid], strict=True)]
            self.assertEqual(outcomes(rows)["both_right"], expected)
            with self.assertRaises(ValueError):
                outcomes(rows[:1])
