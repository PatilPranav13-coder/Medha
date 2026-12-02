"""Recalculate expected answers from the exhibits supplied to both participants."""
from __future__ import annotations

import math
import re
import unittest
from collections import Counter
from pathlib import Path

from evals.research_comparison.disciplines import private_cases, public_cases
from evals.research_comparison.protocol import load_cases


def measurements(text: str) -> list[float]:
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]


class DisciplinePanelTests(unittest.TestCase):
    def test_frozen_public_and_separate_balanced_private_families(self) -> None:
        path = Path(__file__).with_name("disciplines_public.jsonl")
        public = load_cases(path)
        self.assertEqual(public, public_cases())
        self.assertEqual([r["checks"]["numbers"][0]["value"] for r in public], [640, 6, 20, 60])
        rows = private_cases(34)
        self.assertEqual(Counter(r["category"] for r in rows), dict.fromkeys(("physics", "chemistry", "materials", "engineering"), 9))
        counts = Counter(r["family"] for r in rows)
        self.assertEqual(set(counts.values()), {3})
        self.assertEqual(len(counts), 12)
        self.assertTrue(set(counts).isdisjoint(r["family"] for r in public))
        self.assertEqual(rows, private_cases(34))
        self.assertNotEqual(rows, private_cases(35))
        self.assertEqual(len(set(repr(r["evidence"]) for r in rows)), len(rows))

    def test_private_computable_references_follow_evidence(self) -> None:
        for seed in (0, 79, 111):
            for row in private_cases(seed):
                first, second = [e["text"] for e in row["evidence"]]
                data = measurements(first)
                checks = row["checks"]["numbers"]
                if not checks:
                    self.assertIn(row["family"], {"phys-polarimeter-degeneracy", "chem-collinear-spectra",
                                                  "mat-hardness-coupon-confound", "eng-pv-soiling-paired"})
                    self.assertGreaterEqual(len(row["rubric"]), 3)
                    continue
                match row["family"]:
                    case "phys-cavity-group-spacing":
                        target = 299792458 / (2 * data[0] * data[1] * 1e6)
                    case "phys-ringdown-intensity":
                        initial, final, duration, dark = data
                        target = duration / math.log(math.sqrt((initial-dark)/(final-dark)))
                    case "chem-addition-intercept":
                        initial, addition, final, blank = data
                        target = (initial-blank) * addition / (final-initial)
                    case "chem-buffer-capacity":
                        ml, mmol, ph_change = data
                        target = mmol * 1000 / (ml * ph_change)
                    case "mat-tieline-mass-balance":
                        lean, rich, overall = data
                        target = 100 * (overall-lean)/(rich-lean)
                    case "mat-anisotropic-shrinkage":
                        target = (1-math.prod(v/100 for v in data)) * 100
                    case "eng-exchanger-balance":
                        target = data[0] - data[1]*data[2]*measurements(second)[0]
                    case "eng-meter-hold-semantics":
                        initial, power, gap, _, end = data
                        target = (initial * gap + power * (end-gap))/60
                    case other:
                        self.fail(f"Missing independent numerical check for {other}")
                with self.subTest(seed=seed, family=row["family"]):
                    self.assertAlmostEqual(checks[0]["value"], target, places=7)
