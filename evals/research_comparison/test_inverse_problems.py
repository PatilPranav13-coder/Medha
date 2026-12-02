"""Solve the blinded tasks independently from the numbers in the model-facing exhibits."""
from __future__ import annotations

import math
import re
import unittest
from collections import Counter
from pathlib import Path

from evals.research_comparison.inverse_problems import bank
from evals.research_comparison.protocol import load_cases
from evals.research_comparison.report import diagnostics


def values(s: str) -> list[float]:
    return list(map(float,re.findall(r"(?<![\w.])[-−]?\d+(?:\.\d+)?",s.replace("−","-"))))


class InverseProblemTests(unittest.TestCase):
    def test_balanced_independent_families_and_public_calibration(self) -> None:
        public=load_cases(Path(__file__).with_name("inverse_public.jsonl"))
        self.assertEqual(public,bank())
        answers=[[1.5/0.75,1+150/100],[2,12*(20/(20+2*5))**2],
                 [(75-(45-5*0.1*50))/(0.1*50),75/(0.1*50)],[(60-50)/(60-20)*100,0.2*4*(50-20)]]
        for row, expected in zip(public,answers,strict=True):
            self.assertEqual([round(n["value"],6) for n in row["checks"]["numbers"]],
                             [round(x,6) for x in expected])
        generated=bank(22)
        self.assertEqual(generated,bank(22))
        self.assertNotEqual(generated,bank(23))
        self.assertEqual(set(Counter(row["family"] for row in generated).values()),{5})
        self.assertEqual(Counter(row["category"] for row in generated),dict.fromkeys(("physics","chemistry","materials","engineering"),15))
        self.assertTrue({r["family"] for r in generated}.isdisjoint(r["family"] for r in public))
        self.assertEqual(len({repr(r["evidence"]) for r in generated}),60)

    def test_private_answers_reconstructed_from_exhibits(self) -> None:
        for seed in (1,87,190):
            for row in bank(seed):
                one,two,three=[x["text"].removeprefix("Synthetic study exhibit. ") for x in row["evidence"]]
                a=values(one)
                match row["family"]:
                    case "ip-phys-instrument-width":
                        i,o,s=a
                        w=math.sqrt((o-i)*(o+i))
                        expected=[w,math.sqrt((o*s/w)**2+(i*s/w)**2)]
                    case "ip-phys-cavity-loss-separation":
                        short,long,y,z=a
                        loss=(z-y)/(2*(long-short))
                        fixed=y-2*short*loss
                        distance,obs,*_=values(three)
                        expected=[loss,fixed,obs-(2*distance*loss+fixed)]
                    case "ip-chem-saturating-isotherm":
                        c1,q1,c2,q2=a
                        q=(c2-c1)/(c2/q2-c1/q1)
                        k=q1/(c1*(q-q1))
                        c3,q3,*_=values(three)
                        expected=[q,k,q3-q*k*c3/(1+k*c3)]
                    case "ip-chem-mobility-transference":
                        total,delta=a
                        pos=(total+delta)/2
                        expected=[pos,total-pos,values(three)[0]-100*pos/total]
                    case "ip-mat-rotated-conduction":
                        xx,yy,diag=a
                        xy=diag-(xx+yy)/2
                        det=xx*yy-xy**2
                        trace=xx+yy
                        expected=[xy,(trace+math.sqrt(trace**2-4*det))/2]
                    case "ip-mat-arrhenius-midpoint":
                        t1,t2,d1,d2,gas=a
                        slope=(math.log(d2)-math.log(d1))/(1/t2-1/t1)
                        mid=math.exp(math.log(d1)+slope*((1/t1+1/t2)/2-1/t1))
                        expected=[-slope*gas/1000,mid,100*(values(three)[0]-mid)/mid]
                    case "ip-eng-pump-system-intersection":
                        intercept,p,h,k=a
                        speed=values(two)[0]
                        old=math.sqrt((intercept-h)/(p+k))
                        new=math.sqrt((speed**2*intercept-h)/(p+k))
                        expected=[old,new,speed*old-new]
                    case "ip-eng-building-heat-loss":
                        _,dt1,dt2,w1,w2=a
                        u=(w2-w1)/(dt2-dt1)
                        gain=u*dt1-w1
                        dt3,w3,*_=values(three)
                        expected=[u,gain,w3-(u*dt3-gain)]
                    case "ip-phys-two-decay-modes":
                        z0,z1,z2,z3=a
                        # Eliminate one recurrence coefficient; solve the quadratic for its roots.
                        plus=(z0*z3-z1*z2)/(z0*z2-z1*z1)
                        product=(plus*z1-z2)/z0
                        discriminant=math.sqrt(plus**2-4*product)
                        expected=[(plus-discriminant)/2,(plus+discriminant)/2,plus*z3-product*z2]
                    case "ip-chem-reversible-colour-relaxation":
                        dt,_,s0,s1,s2=a
                        retention=(s2-s1)/(s1-s0)
                        limit=s0+(s1-s0)/(1-retention)
                        fraction=(limit-s0)/(values(two)[0]-s0)
                        rate=-math.log(retention)/dt
                        expected=[rate*fraction,rate*(1-fraction),limit+(s0-limit)*retention**3]
                    case "ip-mat-laminate-permutation":
                        parallel,normal=a
                        low=parallel-math.sqrt(parallel*(parallel-normal))
                        high=2*parallel-low
                        w,measured=values(three)
                        amber=min((low,high),key=lambda k:abs(k*w/100+(low+high-k)*(1-w/100)-measured))
                        expected=[low,high,amber]
                    case "ip-eng-hidden-thermal-capacity":
                        power,_,slope,curve,steady=a
                        capacity=power/slope
                        coupling=-curve*capacity/slope
                        expected=[capacity,coupling,1/(steady/power-1/coupling)]
                    case other:
                        self.fail(f"Missing independent check for {other}")
                with self.subTest(seed=seed,case=row["family"]):
                    specs=row["checks"]["numbers"]
                    self.assertEqual(len(specs),len(expected))
                    lines=["[E1] [E2] [E3]"]
                    for actual, spec in zip(expected,specs):
                        self.assertAlmostEqual(actual,spec["value"],delta=spec["atol"])
                        lines.append(f"RESULT: {actual:.8f} {spec['unit']}")
                    self.assertTrue(all(diagnostics(row,{"answer":"\n".join(lines)}).values()))
                    self.assertFalse(diagnostics(row,{"answer":"\n".join(lines[:-1])})["quantity_and_unit"])
                    self.assertFalse(diagnostics(row,{"answer":"\n".join(lines).replace("[E3]","[E4]")})["exhibit_ids"])
