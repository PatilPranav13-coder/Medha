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

    def test_correct_arithmetic_for_the_wrong_quantity_is_never_verified_or_repaired(self):
        inputs = "A constant force of 34 N acts along a displacement of 7 m. "
        for request in ("Calculate work.", "Find the net work done.", "How much work is done?",
                        "What is the mechanical energy?", "Compute the work in J.",
                        "How much work was done?", "How much work did the force do?",
                        "Calculate work (in J).", "Calculate the work performed.", "Calculate the amount of work.",
                        "What’s the spring’s energy?", "How many joules of work are done?",
                        "Calculate the value of the work.", "How much net positive work is done?"):
            for proposed in ("34 / 7 ≈ 4.8571429 N/m.", "34 / 7 = 1 N/m."):
                with self.subTest(request=request, proposed=proposed):
                    result = check_math(inputs + request, proposed)
                    self.assertEqual(result["status"], "unchecked")
                    self.assertIn("incompatible", result["reason"])
                    self.assertEqual(result["answer"], proposed)
            self.assertEqual(check_math(inputs + request, "34 * 7 = 238 J.")["status"], "arithmetic_verified")
        for request in ("Calculate stiffness.", "Find the spring constant.", "Work out the stiffness.",
                        "Find its stiffness k.", "Calculate the spring’s stiffness.", "Find the force constant.",
                        "Estimate stiffness given these values.", "Find the spring   constant."):
            self.assertEqual(check_math(inputs + request, "34 / 7 ≈ 4.8571429 N/m.")["status"], "arithmetic_verified")
            self.assertEqual(check_math(inputs + request, "34 * 7 = 238 J.")["status"], "unchecked")

    def test_compound_targets_have_their_own_dimensions(self):
        for question, good, bad in (
            ("Input is 2 V and output is 6 V. Find the voltage gain.", "6 / 2 = 3.", "6 - 2 = 4 V."),
            ("Power changed from 8 mW to 4 mW. Calculate the power ratio.", "4 / 8 = 0.5.", "8 - 4 = 4 mW."),
            ("A cart covers 6 m in 2 s. What is its current speed?", "6 / 2 = 3 m/s.", "6 / 2 = 3 A."),
        ):
            self.assertEqual(check_math(question, good)["status"], "arithmetic_verified")
            self.assertEqual(check_math(question, bad)["status"], "unchecked")

    def test_acceleration_is_distinct_from_speed_and_the_exponent_is_not_an_operand(self):
        for unit in ("m/s²", "m/s^2", "m/s2"):
            question = f"A mass of 4 kg accelerates at 5 {unit}. Calculate net force."
            self.assertEqual(check_math(question, "4 * 5 = 20 N.")["status"], "arithmetic_verified")
            self.assertIsNone(complete_math(question, "4 * 2"))
        for unit in ("m/s", "m/s^3", "m/s^20"):
            question = f"The measurements are 4 kg and 5 {unit}. Calculate net force."
            self.assertEqual(check_math(question, "4 * 5 = 20 N.")["status"], "unchecked")

    def test_per_unit_targets_require_the_denominator_dimension(self):
        for question, valid, invalid in (
            ("The change is 12 N over 2 m. Give the force change per unit extension.",
             "12 / 2 = 6 N/m.", "12 * 2 = 24 J."),
            ("Energy is 12 J over 2 s. Calculate energy per unit time.",
             "12 / 2 = 6 W.", "12 * 2 = 24 J."),
            ("Work is 12 J over 2 m. Calculate work per unit distance.",
             "12 / 2 = 6 N.", "12 * 2 = 24 J."),
        ):
            with self.subTest(question=question):
                self.assertEqual(check_math(question, valid)["status"], "arithmetic_verified")
                self.assertEqual(check_math(question, invalid)["status"], "unchecked")
        unknown = "The change is 12 N over 2 m. Give the force per widget."
        self.assertEqual(check_math(unknown, "12 / 2 = 6 N/m.")["status"], "unchecked")

    def test_native_planner_requires_a_positive_verification_status(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        import torch

        from medha_local_llm import science_planner as planner

        # Hold the selected formula constant to isolate the verifier's role.
        selector = Mock()
        selector.predict.return_value = ("product", 1.0)
        roles = Mock(names=["left", "right"])
        roles.scores.side_effect = lambda _: torch.zeros(2)
        model = SimpleNamespace(
            state={}, topic=selector, form={"product": selector}, role=roles,
            patterns={"product": {"type": "formula", "operator": "*", "principle": "Product.", "unit": "J"}},
        )
        request = "A constant force of 34 N acts along a displacement of 7 m. Calculate work."
        self.assertTrue(planner.SciencePlanner.propose(model, request)["accepted"])
        for status in ("unchecked", "arithmetic_corrected"):
            with patch.object(planner, "check_math", return_value={"status": status, "reason": "new wording"}):
                self.assertFalse(planner.SciencePlanner.propose(model, request)["accepted"])

    def test_requested_dimensions_are_separate_from_the_operands_and_unit_scale(self):
        problem = "Voltage is 12 V and current is 2 A. "
        self.assertEqual(check_math(problem + "Find electrical power.", "12 / 2 = 6 ohms.")["status"], "unchecked")
        self.assertEqual(check_math(problem + "Calculate its resistance.", "12 * 2 = 24 W.")["status"], "unchecked")
        self.assertEqual(check_math(problem + "Find power.", "12 * 2 = 24 W.")["status"], "arithmetic_verified")
        scaled = "The source gives 5 V and 4 mA. Determine the power."
        self.assertEqual(check_math(scaled, "5 * 4 = 20 mW.")["status"], "arithmetic_verified")
        self.assertEqual(check_math(scaled, "5 * 4 = 20 W.")["status"], "unchecked")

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
