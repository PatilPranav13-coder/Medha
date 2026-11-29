import json
import unittest

from backend.medha_brain import StubBrain
from evals.capability.research_1b import CASES, run, score


class ResearchSmokeTests(unittest.TestCase):
    def test_reference_responses_pass(self):
        for case in CASES:
            with self.subTest(case=case.id):
                payload = json.dumps({
                    "answer": case.expected, "unit": case.unit, "sources": list(case.sources),
                })
                self.assertEqual(score(case, payload), (True, "pass"))

    def test_bad_units_citations_and_types_fail_even_with_correct_value(self):
        case = CASES[0]
        for payload in (
            {"answer": 2, "unit": "V", "sources": ["E1"]},
            {"answer": 2, "unit": "A", "sources": ["E999"]},
            {"answer": 2, "unit": "A", "sources": ["E1", "E1"]},
            {"answer": "2", "unit": "A", "sources": ["E1"]},
            {"answer": float("nan"), "unit": "A", "sources": ["E1"]},
        ):
            with self.subTest(payload=payload):
                self.assertFalse(score(case, json.dumps(payload))[0])

    def test_abstention_does_not_award_a_guess(self):
        case = next(case for case in CASES if case.id == "venue")
        self.assertFalse(score(case, '{"answer":"Room 4","unit":null,"sources":[]}')[0])

    def test_streaming_adapter_and_report(self):
        reply = '{"answer":null,"unit":null,"sources":[]}'
        result = run(StubBrain(reply), "fixture")
        self.assertEqual(result["passed"], 3)
        self.assertEqual(result["total"], 12)
        self.assertEqual(result["domains"]["abstention"], {"passed": 3, "total": 3})
        self.assertNotIn(reply, json.dumps(result))
