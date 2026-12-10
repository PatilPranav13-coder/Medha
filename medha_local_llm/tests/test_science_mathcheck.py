"""Regression tests for operand grounding, explicit arithmetic and conservative rewriting."""

import sys
import unittest
from pathlib import Path

if __name__ == "test_science_mathcheck":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha_local_llm.science_mathcheck import check_math, complete_math


class ScientificMathCheckTests(unittest.TestCase):
    speed = "A marker travels 13 m in 4 s. Estimate its mean speed."

    def test_corrects_the_observed_speed_error_without_rewriting_explanation(self):
        wrong = "Divide distance by elapsed time. 13 / 4 = 4.75 m/s."
        result = check_math(self.speed, wrong)
        self.assertEqual(result["status"], "arithmetic_corrected")
        self.assertEqual(result["raw_answer"], wrong)
        self.assertEqual(result["answer"], wrong.replace("4.75", "3.25"))
        self.assertEqual(result["expression"], "13 / 4")
        self.assertEqual(check_math(self.speed, result["answer"])["status"], "arithmetic_verified")

    def test_checks_compound_units_scales_and_rounded_square_roots(self):
        items = [
            (
                "Flow is 8 L/s at 3 mg/L. Find the solute mass rate.",
                "Multiply flow by concentration. 8 × 3 = 24 mg/s.",
            ),
            ("The voltage is 12 V and current is 2 A. Compute resistance.", "12 / 2 = 6 ohms."),
            ("Dry soil weighs 12 g and occupies 4 cm³. Find bulk density.", "12 / 4 = 3 g/cm^3."),
            (
                "The single-reading SD is 6 mg for 8 independent readings. Estimate standard error.",
                "6 / sqrt(8) ~ 2.12 mg.",
            ),
            (
                "An optical reference is 8 mW; transmitted power is 4 mW. Estimate the fraction.",
                "4 / 8 = 0.5.",
            ),
            (
                "Reference is 2 counts/s; the dark rate is 7 counts/s. Calculate the net rate.",
                "2 - 7 = -5 counts/s.",
            ),
            ("What is (3+4)*2?", "(3 + 4) * 2 = 14."),
            ("Reference is -2 K and the change is 3 K. Calculate temperature.", "-2 + 3 = 1 K."),
        ]
        for question, answer in items:
            with self.subTest(question=question):
                checked = check_math(question, answer)
                self.assertEqual(checked["status"], "arithmetic_verified", checked)
                self.assertEqual(checked["answer"], answer)
        # Changing the result scale without changing the magnitudes is not a valid correction.
        for bad in ("13 / 4 = 3.25 km/s.", "13 / 4 = 3.25 g/cm3.", "13 / 4 = 3.25 furlongs."):
            self.assertEqual(check_math(self.speed, bad)["status"], "unchecked")

    def test_rejects_unsafe_unsupported_and_malformed_calculations(self):
        for expression in (
            "13 ** 4",
            "13 // 4",
            "__import__('os')",
            "sqrt.__call__(4)",
            "sqrt(4, 13)",
            "13 / 0",
            "13 / (4 - 4)",
            "sqrt(-4)",
            "[13,4][0]",
            "(" * 9 + "13 + 4" + ")" * 9,
            "13" * 100 + " / 4",
            "13 / 4; 1",
            "1e9999 * 13",
            "13 & 4",
            "13 % 4",
            "nan",
        ):
            with self.subTest(expression=expression):
                self.assertIsNone(complete_math(self.speed + " Zero is 0.", expression))
                source = expression + " = 5 m/s."
                result = check_math(self.speed, source)
                self.assertEqual(result["status"], "unchecked")
                self.assertEqual(result["answer"], source)

    def test_requires_question_operands_and_declines_ambiguous_text(self):
        for question, answer in [
            (self.speed, "17 / 4 = 3 m/s."),
            (self.speed, "13 / 13 = 1."),
            (self.speed, "A competing answer is 9. 13 / 4 = 4.75 m/s."),
            (self.speed, "13 / 4 = 4.75 m/s, so the answer is 9."),
            (self.speed, "garbled / / 13 / 4 = 4.75 m/s."),
            (self.speed, "13 / 4 = 4.75 m/s. 13 / 4 = 3.25 m/s."),
            (self.speed, "13 / 4 = 4.75"),
            (self.speed, "The result is approximately five."),
            ("Sensor 13 m is 4 s late. What color is the apparatus?", "13 / 4 = 4.75 m/s."),
            ("A cart travels 13 m in 4 s. Find its speed in km/h.", "13 / 4 = 4.75 m/s."),
            ("A cart travels 13 m in 4 s. Find its speed in knots.", "13 / 4 = 4.75 m/s."),
            ("Mass is 13 mg / unknown and time is 4 s. Compute the rate.", "13 / 4 = 4.75 mg/s."),
            ("The two values are 13 mg and 4 s. Calculate the difference.", "13 - 4 = 9 mg."),
            ("The 13 kg and 4 g masses are known. Calculate the total mass.", "13 + 4 = 17 kg."),
        ]:
            with self.subTest(answer=answer):
                checked = check_math(question, answer)
                self.assertEqual(checked["status"], "unchecked", checked)
                self.assertEqual(checked["answer"], answer)

    def test_completion_returns_only_the_calculated_rhs_or_none(self):
        self.assertEqual(complete_math(self.speed, "13 / 4"), "3.25")
        self.assertEqual(complete_math("The given values are 2.5, 4 and 3.", "(2.5 + 4) * 3"), "19.5")
        self.assertEqual(complete_math("Single-reading SD 6 mg; 8 replicates.", "6 / sqrt(8)"), "2.1213203")
        self.assertEqual(complete_math("A reference at -2 and offset 5.", "-2 + 5"), "3")
        self.assertIsNone(complete_math("A reference at -2 and offset 5.", "2 + 5"))
        self.assertIsNone(complete_math("During trial 18 the stream travels 13 m in 4 s.", "18 / 4"))
        self.assertIsNone(complete_math(self.speed, "13 / 6"))
        self.assertIsNone(complete_math("Calculate 3 times 0.", "3 / 0"))
        self.assertIsNone(complete_math("Given -4.", "sqrt(-4)"))
        self.assertIsNone(complete_math("A mass of 1234567890123456789 g.", "1234567890123456789 * 1"))
        self.assertIsNone(complete_math("Use 2 and 5.", "2_0 + 5"))
        self.assertEqual(complete_math("The inputs are 2 and 5.", "2 - 5"), "-3")
        self.assertIsNone(complete_math("x" * 4097, "2 + 3"))

    def test_a_rounded_correction_does_not_claim_exact_equality(self):
        question = "A cart moves 1 m in 3 s. Calculate the mean speed."
        answer = check_math(question, "1 / 3 = 0.4 m/s.")
        self.assertEqual(answer["status"], "arithmetic_corrected")
        self.assertEqual(answer["answer"], "1 / 3 ≈ 0.33333333 m/s.")
        self.assertEqual(check_math(question, answer["answer"])["status"], "arithmetic_verified")
