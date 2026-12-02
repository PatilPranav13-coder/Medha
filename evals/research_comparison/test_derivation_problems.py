"""Blind packets, physical limits and scoring of held-out laws."""
import copy
import json
import math
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from .derivation_problems import bank, bound, compliance, high_voltage, recycle_value, step
from .laws import agrees, validate
from .protocol import prepare, rows, write_rows
from .report import diagnostics


class DerivationProblems(unittest.TestCase):
    def test_case_distribution_and_reference_predictions(self) -> None:
        private = bank(821)
        public = bank()
        self.assertEqual(dict(Counter(r["category"] for r in private)), dict.fromkeys(
            ("physics","chemistry","materials","engineering"),10))
        self.assertEqual(set(Counter(r["family"] for r in private).values()), {5})
        self.assertFalse({r["family"] for r in private} & {r["family"] for r in public})
        self.assertEqual(len({json.dumps(r["evidence"]) for r in private}),40)
        self.assertEqual(bank(821),private)
        self.assertNotEqual(private,bank(822))
        self.assertEqual(public,rows(Path(__file__).with_name("derivations_public.jsonl")))
        for row in public+private:
            with self.subTest(family=row["family"]):
                spec = row["checks"]["law"]
                validate(spec)
                self.assertTrue(agrees(row["reference_answer"],spec))
                self.assertFalse(agrees("LAW: "+str(spec["probes"][0]["value"]),spec))
                self.assertTrue(all(math.isfinite(n["value"]) for n in row["checks"]["numbers"]))

    def test_reviewer_data_stays_out_of_model_requests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = bank(25,1)
            write_rows(root/"cases.jsonl",cases)
            prepare(root/"cases.jsonl",root/"study",words=600,tokens=1800)
            requests = rows(root/"study/requests.jsonl")
            self.assertEqual(8,len(requests))
            for case,request in zip(cases,requests,strict=True):
                raw = json.dumps(request)
                self.assertIn("LAW:",raw)
                for hidden in ("probes","reference_answer","rubric",case["reference_answer"].splitlines()[-1]):
                    self.assertNotIn(hidden,raw)
                line = case["reference_answer"].splitlines()[-1]
                keys = ["RESULT: {} {}".format(n["value"],n["unit"]) for n in case["checks"]["numbers"]]
                answer = "\n".join(["[E1] [E2] [E3]",line,*keys])
                self.assertTrue(all(diagnostics(case,{"answer":answer}).values()))
                wrong = diagnostics(case,{"answer":answer.replace(line,"LAW: 1")})
                self.assertEqual(wrong,{"predictive_law":False,"quantity_and_unit":True,"exhibit_ids":True})

    def test_physical_limits_and_balances(self) -> None:
        self.assertAlmostEqual(bound(2,2,1),1)
        self.assertAlmostEqual(recycle_value(.5,1,2,0),1/3)
        self.assertAlmostEqual(compliance(20,5,2,0),1/20)
        self.assertAlmostEqual(compliance(20,5,2,1000),1/5)
        self.assertEqual(step(2,4,6,0),0)
        self.assertAlmostEqual(high_voltage(12,2,13.5),9)
        self.assertAlmostEqual(high_voltage(12,2,18),6,places=6)

    def test_only_bounded_arithmetic_and_unique_variable_settings(self) -> None:
        spec = {"variables":["x"],"probes":[{"at":[x],"value":2*x} for x in range(1,9)]}
        self.assertTrue(agrees("LAW: x+x",spec))
        self.assertTrue(agrees("LAW: X+x",spec))
        self.assertTrue(agrees("LAW: sqrt(4*x**2)",spec))
        for expr in ("x.__class__", "__import__('os')", "open(x)", "(lambda x: x)(x)",
                     "[2*x]", "x//1", "x**9999","(1e99*1e99)*x", "exp(999)", "log(-1)", "x/0",
                     "True*x*2", "2*y", "x+"*49+"x", "2*x"+" "*255+"+1",
                     "2*x\nLAW: 2*x"):
            self.assertFalse(agrees("LAW: "+expr,spec),expr)
        for change in ({"variables":["sqrt"]},{"variables":["bad.name"]},{"variables":["x","x"]},
                       {"probes":spec["probes"][:3]},{"probes":spec["probes"][:1]*8},
                       {"probes":[{"at":[x],"value":1} for x in range(8)]}):
            with self.assertRaises(ValueError):
                validate(spec|change)
        bad = copy.deepcopy(spec)
        bad["probes"][0]["at"][0] = True
        with self.assertRaises(ValueError):
            validate(bad)
