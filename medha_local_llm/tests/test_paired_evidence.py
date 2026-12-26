"""Regression checks for the offline scientific evidence experiment."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import torch

if __name__ == "test_paired_evidence":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha_local_llm.paired_evidence import EvidenceHead, FilteredPlanner, _cutoff, masked_features
from medha_local_llm.unified import UnifiedMedha

TRAIN = [
    ("Same specimen has 8 g and 3 cm3.", "Different specimens have 8 g and 3 cm3."),
    ("Record 6 g and 4 cm3 on the same sample.", "Record 6 g and 4 cm3 on different samples."),
    ("The same rod weighs 7 g.", "A different rod weighs 7 g."),
]
DEV = [("Same object, 2 g with 1 cm3.", "Different objects, 2 g with 1 cm3.")]


class PairedEvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.head = EvidenceHead.fit(TRAIN, DEV)

    def test_learns_masked_contrasts_and_round_trips_weights_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.pt"
            torch.save(self.head.state_dict(), path)
            state = torch.load(path, weights_only=True, map_location="cpu")
            before = torch.random.get_rng_state()
            restored = EvidenceHead(state)
            other = EvidenceHead.fit(TRAIN, DEV)
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
            self.assertEqual(self.head.threshold, other.threshold)
            for model in (restored, other):
                self.assertTrue(model.supports("Same object, 127 g with 562 cm3."))
                self.assertFalse(model.supports("Different objects, 127 g with 562 cm3."))
                self.assertFalse(model.supports("!?"))
                self.assertFalse(model.supports("same " * 1000))

    def test_refuses_calibration_leaks_and_contradictory_templates(self) -> None:
        leak = ("Same specimen has 99 g and 1 cm3.", "Another sample.")
        with self.assertRaisesRegex(ValueError, "overlaps"):
            EvidenceHead.fit(TRAIN, [leak])
        with self.assertRaisesRegex(ValueError, "repeated"):
            EvidenceHead.fit([*TRAIN, (leak[1], leak[0])], DEV)
        with self.assertRaisesRegex(ValueError, "coverage"):
            EvidenceHead.fit(TRAIN, [("qzx", "qry")])

    def test_numeric_scripts_share_one_masked_representation(self) -> None:
        for phrase in ("−2.5 grams", "९ grams", "١.٥ g", "２ g"):
            self.assertEqual(masked_features(phrase), ("b:# g", "w:#", "w:g"))
        with self.assertRaisesRegex(ValueError, "overlaps"):
            EvidenceHead.fit(TRAIN, [("Same specimen has ९९ g and १ cm3.", "Other specimens.")])

    def test_cutoff_retains_nine_of_ten_and_prefers_coverage_on_ties(self) -> None:
        scores = torch.tensor([[float(i), 0.1] for i in range(10)]).flatten()
        self.assertEqual(_cutoff(scores), 1.0)
        scores[1::2] = -1
        self.assertEqual(_cutoff(scores), 0.0)
        scores[0] = float("nan")
        with self.assertRaises(ValueError):
            _cutoff(scores)

    def test_rejects_malformed_or_nonfinite_models(self) -> None:
        state = self.head.state_dict()
        for changes in ({"format": "unknown"}, {"terms": ["x", "x"]}, {"threshold": True},
                        {"threshold": float("inf")}, {"weights": {}}, {"terms": []}):
            with self.assertRaises(ValueError):
                EvidenceHead({**state, **changes})
        for bad in (torch.zeros(1), torch.zeros(16, dtype=torch.float64),
                    torch.full((16,), float("nan")), torch.full((16,), float("inf"))):
            with self.assertRaises(ValueError):
                EvidenceHead({**state, "weights": {**state["weights"], "0.bias": bad}})

    def test_inference_abstains_on_nonfinite_or_missing_features(self) -> None:
        self.head.threshold = -1e6
        self.assertFalse(self.head.supports("qzx"))
        with torch.no_grad():
            self.head.model[-1].bias.fill_(float("nan"))
        self.assertFalse(self.head.supports(DEV[0][0]))

    def test_veto_never_authorizes_or_repairs_a_formula_or_returns_the_draft(self) -> None:
        prior = Mock()
        planner = FilteredPlanner(prior, self.head)
        supported, incomplete = DEV[0]
        formula = {"accepted": True, "source": "learned_formula", "unit_check": "arithmetic_verified",
                   "answer": "2 / 1 = 2 g/cm3."}
        prior.propose.return_value = formula
        self.assertIs(planner.propose(supported), formula)
        self.assertEqual(planner.propose(incomplete), {"accepted": False, "source": "insufficient_inputs"})
        chat = Mock(science_planner=planner)
        answer = UnifiedMedha.checked_answer(chat, incomplete, "unverified value")
        self.assertTrue(answer.startswith("I don’t know"))
        self.assertNotIn("unverified value", answer)
        for plan in ({"accepted": False}, {"accepted": True, "source": "learned_explanation"}):
            prior.propose.return_value = plan
            self.assertIs(planner.propose(incomplete), plan)
        prior.propose.return_value = {**formula, "unit_check": "unchecked"}
        self.assertTrue(UnifiedMedha.checked_answer(chat, supported, "value").startswith("I don’t know"))
