"""Exercise private case generation, physical inverse problems and blinded scoring."""
import math
import random
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from .chemistry_problems import R, bank, diffusion, equilibrium, residual_sd
from .laws import agrees, validate
from .protocol import prepare, rows, write_rows
from .report import diagnostics


class ChemistryProblems(unittest.TestCase):
    def test_reference_laws_and_misspecified_alternatives(self):
        wrong = {
            "der-chem-vanthoff-curvature": f"log(k0)+h*(1/t0-1/t)/{R}",
            "der-chem-vapour-equilibrium": "x*p/(x*p+(1-x)*q)",
            "der-chem-isotope-spectrum": "w*s-2*a*s*(n+1)+b",
            "der-chem-diffusion-mixture": "u**4",
            "der-chem-osmometry-covariance": "sigma*sqrt(2)",
        }
        panel = bank(1343)
        self.assertEqual(bank(1343), panel)
        self.assertNotEqual(bank(216), panel)
        self.assertEqual(Counter(c["family"] for c in panel), dict.fromkeys(wrong,6))
        for case in panel:
            law = case["checks"]["law"]
            validate(law)
            self.assertTrue(agrees(case["reference_answer"],law))
            self.assertFalse(agrees("LAW: "+wrong[case["family"]],law))
            results = [f"RESULT: {k['value']} {k['unit']}" for k in case["checks"]["numbers"]]
            answer = "\n".join(["[E1] [E2] [E3]", case["reference_answer"], *results])
            self.assertTrue(all(diagnostics(case,{"answer":answer}).values()))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_rows(root/"cases.jsonl",panel)
            prepare(root/"cases.jsonl",root/"study",words=600,tokens=1800)
            for case, packet in zip(panel,rows(root/"study/requests.jsonl"),strict=True):
                self.assertEqual(packet["attempts"],1)
                self.assertNotIn("probes",packet)
                self.assertNotIn(case["reference_answer"].splitlines()[-1],packet["messages"][1]["content"])

    def test_invert_rounded_exhibits_without_generator_parameters(self):
        for seed in range(15):
            rng = random.Random(seed)
            case = diffusion(rng)
            text = case["evidence"][0]["text"]
            u,v,w = [float(n) for n in re.findall(r"S[123]=(\d+\.\d+)",text)]
            interval = float(re.search(r"times ([.0-9]+) ms",text)[1])
            a = (w-u*v)/(v-u*u)
            b = a*u-v
            roots = [(a+i*math.sqrt(a*a-4*b))/2 for i in (-1,1)]
            predicted = [-math.log(x)/interval for x in roots]
            predicted.extend([(roots[1]-u)/(roots[1]-roots[0]), a*w-b*v])
            for answer, expected in zip(predicted, case["checks"]["numbers"],strict=True):
                self.assertAlmostEqual(answer,expected["value"],delta=expected["atol"])
            case = equilibrium(rng)
            text = case["evidence"][0]["text"]
            t0,k0,cold,hot,k1,k2 = map(float,re.findall(r"\d+(?:\.\d+)?",text.split("at t0=")[1]))
            coeffs = [(1/t0-1/t, math.log(t/t0)-1+t0/t, R*math.log(k/k0))
                      for t,k in [(cold,k1),(hot,k2)]]
            (x,y,z),(u,v,w) = coeffs
            for answer,expected in zip([(z*v-y*w)/(x*v-y*u),(x*w-z*u)/(x*v-y*u)],
                                       case["checks"]["numbers"][:2],strict=True):
                self.assertAlmostEqual(answer,expected["value"],delta=expected["atol"])
        self.assertAlmostEqual(residual_sd(3,1)**2,20)
