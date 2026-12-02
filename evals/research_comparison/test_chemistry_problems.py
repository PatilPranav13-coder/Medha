"""Independent physical closure checks and blind chemistry decision scoring."""
import json
import math
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from .chemistry_problems import bank, bubble, distribution, osmotic, product, pulse
from .laws import agrees
from .protocol import blind, load_cases, prepare, rows, write_rows
from .report import diagnostics, score

NUMBER = r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"


def value(pattern: str, text: str) -> float:
    match = re.search(pattern,text)
    if not match:
        raise AssertionError(pattern)
    return float(match[1])


def expected_results(row: dict) -> list[float]:
    """Invert only the figures visible to a participant, including their printed precision."""
    first,_,third=(e["text"] for e in row["evidence"])
    family=row["family"].removeprefix("der-chem-")
    if family=="fluorescence-identifiability":
        q=value("At quencher q="+NUMBER,first)
        intensity=re.search("values are "+NUMBER+" and "+NUMBER,first)
        f1,f2=(1/float(z)-1 for z in intensity.groups())
        prod=(f2-2*f1)/(2*q*q)
        total=f1/q-prod*q
        disc=math.sqrt(total*total-4*prod)
        probe=value("At q="+NUMBER,third)
        return [(total-disc)/2,(total+disc)/2,1/(1+total*probe+prod*probe**2)]
    if family=="partition-association":
        u,t=value("ratio u="+NUMBER,first),value("t="+NUMBER,first)
        obs=re.search("ratios "+NUMBER+" and "+NUMBER,first)
        lo,hi=map(float,obs.groups())
        slope=(hi-lo)/t
        intercept=lo-slope*t
        return [intercept*(1+u),slope/(2*intercept**2),intercept+slope*value("aqueous total t="+NUMBER,third)]
    if family=="donnan-partition":
        plus,minus=map(float,re.search("cations measure "+NUMBER+" and anions "+NUMBER,first).groups())
        s=value("salt s="+NUMBER,first)
        charge,k=plus-minus,math.sqrt(plus*minus)/s
        new=value("concentration s="+NUMBER,third)
        return [charge,k,math.hypot(charge,2*k*new)-2*new]
    if family=="sequential-rate-order":
        prod=value(r"C''\(0\)="+NUMBER,first)
        total=-value(r"C'''\(0\)="+NUMBER,first)/prod
        low=(total-math.sqrt(total**2-4*prod))/2
        high=prod/low
        t=value("At t="+NUMBER,third)
        return [low,high,1-(high*math.exp(-low*t)-low*math.exp(-high*t))/(high-low)]
    if family=="gibbs-duhem-control":
        p,q=value("p="+NUMBER,first),value("q="+NUMBER,first)
        a=4*math.log(2*value("bubble pressure is "+NUMBER,first)/(p+q))
        x=value("at x="+NUMBER,third)
        left=x*p*math.exp(a*(1-x)**2)
        pressure=left+(1-x)*q*math.exp(a*x*x)
        return [a,pressure,left/pressure]
    if family=="chromatographic-dispersion":
        short,long=map(float,re.search("l="+NUMBER+" and "+NUMBER,first).groups())
        a=value("term a="+NUMBER,first)
        h1=value("u=1: "+NUMBER,first)/(long-short)-a
        h2=4*value("u=2: "+NUMBER,first)/(long-short)-a
        c=(2*h2-h1)/3
        b=h1-c
        return [b,c,math.sqrt(b/c)]
    return [.3,.42] if family=="isotope-pairing" else [8.,24.]



def control_predictions(row: dict) -> tuple[float,float]:
    """Recompute both labeled controls from participant evidence, independent of the key."""
    first,_,control = (e["text"] for e in row["evidence"])
    option = control.split(" A: ")[1].split(". B: ")[0]
    family = row["family"].removeprefix("der-chem-")
    numeric = [entry["value"] for entry in row["checks"]["numbers"]]
    if family=="fluorescence-identifiability":
        small,large,_ = numeric
        q=value("At q="+NUMBER,control)
        return ordered("smaller" in option,1/(1+small*q),1/(1+large*q))
    if family=="partition-association":
        p,h,_=numeric
        t=value("aqueous total t="+NUMBER,control)
        u=value("ratio u="+NUMBER,first)
        return ordered("dimers" in option,1/(1+2*h*p*t/(1+u)),1.)
    if family=="donnan-partition":
        charge,_,_=numeric
        salt=value("salt s="+NUMBER,first)
        new=value("concentration s="+NUMBER,control)
        return ordered("stays" in option,charge,charge*math.sqrt(new/salt))
    if family=="sequential-rate-order":
        slow,fast,_=numeric
        t=value("At t="+NUMBER,control)
        scale=(math.exp(-slow*t)-math.exp(-fast*t))/(fast-slow)
        return ordered("slower" in option,slow*scale,fast*scale)
    if family=="gibbs-duhem-control":
        parameter,_,_=numeric
        p,q,x = value("p="+NUMBER,first),value("q="+NUMBER,first),value("at x="+NUMBER,control)
        thermodynamic=x*p*math.exp(parameter*(1-x)**2)+(1-x)*q*math.exp(parameter*x*x)
        instrumental=(x*p+(1-x)*q)*math.exp(parameter*x*(1-x))
        return ordered("thermodynamic" in option,thermodynamic,instrumental)
    if family=="chromatographic-dispersion":
        v=value("temporal variance "+NUMBER,control)
        return ordered("time variance" in option,v,v/4)
    if family=="isotope-pairing":
        return ordered("independently" in option,2*.3*.7,0.)
    if family=="extensive-mixing-heat":
        return ordered("extensive" in option,24.,12.)
    raise AssertionError(family)


def ordered(first: bool, a: float,b: float) -> tuple[float,float]:
    return (a,b) if first else (b,a)


class ChemistryProblems(unittest.TestCase):
    def test_sealed_variants_cover_all_four_evidence_outcomes(self) -> None:
        public,private=bank(),bank(627)
        self.assertEqual(public,rows(Path(__file__).with_name("chemistry_public.jsonl")))
        self.assertEqual(private,bank(627))
        self.assertNotEqual(private,bank(626))
        self.assertEqual(Counter(r["checks"]["decision"] for r in private),{"A":9,"B":9,"BOTH":6,"NEITHER":6})
        self.assertEqual({r["category"] for r in public+private},{"chemistry"})
        self.assertFalse({r["family"] for r in public}&{r["family"] for r in private})
        for name in {r["family"] for r in private}:
            group=[r for r in private if r["family"]==name]
            self.assertEqual(len({r["evidence"][0]["text"] for r in group}),5)
            self.assertEqual({r["checks"]["decision"] for r in group},{"A","B","BOTH","NEITHER"})
        for row in public+private:
            with self.subTest(case=row["id"]):
                evidence=row["evidence"][2]["text"]
                measured=value("Control reading = "+NUMBER,evidence)
                sigma=value("standard uncertainty = "+NUMBER,evidence)
                accepted=[label for label,pred in zip("AB",control_predictions(row),strict=True)
                          if abs(pred-measured)<=2*sigma]
                key={0:"NEITHER",2:"BOTH"}.get(len(accepted),"".join(accepted))
                self.assertEqual(row["checks"]["decision"],key)
                for num,want in zip(row["checks"]["numbers"],expected_results(row),strict=True):
                    self.assertAlmostEqual(num["value"],want,delta=num["atol"]/10)
                self.assertTrue(agrees(row["reference_answer"],row["checks"]["law"]))
                self.assertEqual(len(row["checks"]["law"]["probes"]),8)

    def test_laws_obey_chemical_limits(self) -> None:
        self.assertAlmostEqual(distribution(3,0,2,5),.5)
        self.assertAlmostEqual(osmotic(0,1,7),0)
        self.assertAlmostEqual(osmotic(8,1,0),8)
        self.assertAlmostEqual(product(1,1,2),1-3*math.exp(-2))
        self.assertAlmostEqual(product(1,2,.75),product(2,1,.75))
        self.assertAlmostEqual(product(.3,1.5,0),0.)
        self.assertAlmostEqual(bubble(0,.4,20,10),14)
        self.assertAlmostEqual(pulse(.2,1,.4,2,0,.3),.3)

    def test_scorer_accepts_one_explicit_decision_and_keeps_keys_private(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            cases=bank(133)
            write_rows(root/"input",cases)
            prepare(root/"input",root/"run",words=650,tokens=1900)
            packets=rows(root/"run/requests.jsonl")
            for row,packet in zip(cases,packets,strict=True):
                raw=json.dumps(packet)
                for secret in ("reference_answer","probes","Control predictions A=","accepted candidates:"):
                    self.assertNotIn(secret,raw)
                key=row["checks"]["decision"]
                answer=row["reference_answer"]+"\n[E1] [E2] [E3]\n"+"\n".join(
                    f"RESULT: {n['value']} {n['unit']}" for n in row["checks"]["numbers"])
                self.assertTrue(all(diagnostics(row,{"answer":answer}).values()))
                for invalid in ("","DECISION: A or B",f"DECISION: {key}\nDECISION: {key}","DECISION: whichever"):
                    wrong=answer.replace(f"DECISION: {key}",invalid)
                    check=diagnostics(row,{"answer":wrong})
                    self.assertFalse(check["model_discrimination"])
                    self.assertTrue(check["quantity_and_unit"] and check["predictive_law"])
            cases[0]["checks"]["decision"]=True
            write_rows(root/"invalid",cases)
            with self.assertRaisesRegex(ValueError,"blinded model decision"):
                load_cases(root/"invalid")

    def test_missing_answers_and_invalid_decisions_stay_in_the_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            cases=bank()
            write_rows(root/"cases",cases)
            run=root/"study"
            prepare(root/"cases",run,words=650,tokens=1900)
            templates=rows(run/"answers.template.jsonl")
            left=[dict(t,answer="DECISION: "+c["checks"]["decision"]) for t,c in zip(templates,cases,strict=True)]
            right=[dict(templates[0],answer="DECISION: A\nDECISION: B")]
            write_rows(root/"left",left)
            write_rows(root/"right",right)
            blind(run,root/"left",root/"right","fixture-1","fixture-2")
            report=score(run,run/"pairing/reviewer/judgments.template.jsonl",root/"report")
            self.assertEqual(report["machine_diagnostics"]["right"]["model_discrimination"],{"attempted":2,"passed":0})
            self.assertEqual(report["control_decisions_expected_by_reported"]["right"],
                             {"A":{"INVALID":1},"BOTH":{"MISSING":1}})
            saved=json.loads((root/"report/report.json").read_bytes())
            self.assertEqual(saved["control_decisions_expected_by_reported"],report["control_decisions_expected_by_reported"])
