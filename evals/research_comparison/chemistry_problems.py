"""Chemical mechanism discrimination from calibrated models and an independent measurement."""
from __future__ import annotations

import argparse
import math
import random
import secrets
from pathlib import Path

from .cases import write_private_bank
from .derivation_problems import problem
from .protocol import write_rows

Rng = random.Random
DECIDE = ("Derive the requested LAW and compute both candidates' control predictions. "
          "Use only the stated measurement uncertainty; take calibration values as exact to the shown precision. "
          "Accept a control prediction within two standard uncertainties of the observation. "
          "Give A or B if only that candidate qualifies, BOTH if both qualify, or NEITHER if both fail. "
          "Before the final RESULT lines write one separate DECISION: line with exactly one of these four choices. "
          "Name a follow-up experiment that could distinguish the explanations.")


def control(row: dict, rng: Rng, mode: str, first: tuple[str,float], second: tuple[str,float], unit: str) -> dict:
    # Randomize the labels independently of family and of which outcome will be resolvable.
    candidates = [first,second]
    rng.shuffle(candidates)
    (model_a,a),(model_b,b) = candidates
    gap = abs(a-b)
    if gap < 1e-6 or mode not in {"A","B","both","neither"}:
        raise ValueError("Control models must be distinguishable at sufficiently high precision")
    center = (a+b)/2
    if mode in ("A","B"):
        center = a+.08*(b-a) if mode=="A" else b+.08*(a-b)
    sigma = gap*(.36 if mode=="both" else .085)
    # Round-trip the displayed observations before deriving the answer key.
    center, sigma = float(f"{center:.10g}"), float(f"{sigma:.10g}")
    fits = [letter for letter,v in zip("AB",(a,b),strict=True) if abs(v-center)<=2*sigma]
    decision = fits[0] if len(fits)==1 else "BOTH" if fits else "NEITHER"
    row["evidence"][2]["text"] += (f" A: {model_a}. B: {model_b}. Control reading = {center:.10g} {unit}, "
                                   f"standard uncertainty = {sigma:.10g} {unit}.")
    row["checks"]["decision"] = decision
    row["reference_answer"] += (f"\nControl predictions A={a:.10g}, B={b:.10g} {unit}; "
                                f"accepted candidates: {','.join(fits) or 'neither'}.\nDECISION: {decision}")
    return row


def quenching(r: Rng, mode: str) -> dict:
    low,high = r.randint(1,5)/5,r.randint(8,16)/5
    q, qc = r.randint(2,6)/4,r.randint(4,10)/5

    def intensity(k: float, h: float, q: float) -> float:
        free_fraction = 1/(1+h*q)
        emitting_lifetime = 1/(1+k*q)
        return free_fraction*emitting_lifetime

    row = problem("chemistry","chem-fluorescence-identifiability",
        "Derive I/I0 for independent static and dynamic quenching in k,h,q. Infer the smaller and larger Stern–Volmer constants in order, then predict I/I0 at the control concentration. Explain the symmetry of the intensity data. "+DECIDE,
        (f"At quencher q={q} and {2*q} mM, the measured I/I0 values are {intensity(low,high,q):.12g} and {intensity(low,high,2*q):.12g}. Free quencher stays at the stated concentration.",
         "Dynamic quenching shortens excited-state lifetime by the factor 1/(1+k*q); static 1:1 complex formation leaves only the fraction 1/(1+h*q) fluorescent. Emission from the remaining molecules is proportional to lifetime.",
         f"At q={qc} mM an independent pulsed experiment reads lifetime relative to the unquenched lifetime."),
        [(low,"mM^-1",.002),(high,"mM^-1",.002),(intensity(low,high,qc),"ratio",.001)],
        "From the intercept-normalized inverse intensity subtract one. The linear and quadratic coefficients give the sum and product of the two constants. Their assignment requires lifetime or independent speciation.",
        ("Recover both roots and explain their permutation symmetry.","Derive both control predictions and apply the stated resolution rule.","Specify an independent concentration-resolved lifetime or complexation test."),
        "k h q","1/((1+k*q)*(1+h*q))",[[r.uniform(.1,2),r.uniform(.1,4),r.uniform(.2,3)] for _ in range(8)],intensity)
    return control(row,r,mode,("the smaller constant is dynamic",1/(1+low*qc)),("the larger constant is dynamic",1/(1+high*qc)),"ratio")


def distribution(p: float, h: float, t: float, u: float) -> float:
    neutral=t/(1+u)
    organic=p*neutral
    return (organic+2*h*organic**2)/t


def extraction(r: Rng, mode: str) -> dict:
    p,h,u = r.randint(3,12)/2,r.randint(2,8)/10,r.randint(1,5)
    t,q = r.randint(2,6)/2,r.randint(4,9)/2
    monomer=p*q/(1+u)
    row=problem("chemistry","chem-partition-association",
        "Derive the apparent organic/aqueous analytical concentration ratio in p,h,t,u. Infer p and apparent h; predict the ratio at the control concentration. Explain why the optical calibration cannot distinguish true association from a detector artifact. "+DECIDE,
        (f"At fixed ionized/neutral aqueous ratio u={u}, t={t} and {2*t} mM total aqueous dye give apparent distribution ratios {distribution(p,h,t,u):.12g} and {distribution(p,h,2*t,u):.12g}. Phase concentrations are equilibrium values.",
         "Only neutral monomer partitions, with p=[monomer]org/[neutral]aq. For organic monomer m, both proposed optical models read m+2*h*m^2 in monomer equivalents; h has units mM^-1.",
         f"At aqueous total t={q} mM, same u, a calibrated orthogonal measurement estimates the fraction of true organic solute units present as monomers. It preserves equilibrium and is linear in species concentration."),
        [(p,"ratio",.002),(h,"mM^-1",.002),(distribution(p,h,q,u),"ratio",.002)],
        "Divide the apparent organic concentration by the measured aqueous total. The intercept of distribution versus t gives p/(1+u); the slope gives 2h times the square of that intercept. Optical response alone cannot identify association.",
        ("Use the aqueous and organic mass balances including two units per dimer.","Infer parameters and compare independent true-monomer fractions.","Give an orthogonal concentration or dilution series and account for re-equilibration."),
        "p h t u","p/(1+u)+2*h*t*(p/(1+u))**2",[[r.uniform(.4,6),r.uniform(.1,.8),r.uniform(.2,5),r.uniform(.1,8)] for _ in range(8)],distribution)
    return control(row,r,mode,("organic dimers at concentration h*m^2 generate the excess response",1/(1+2*h*monomer)),
                   ("all organic dye is monomer and the excess comes from a quadratic optical response",1.),"fraction")


def osmotic(x: float, k: float, s: float) -> float:
    coion = 2*(k*s)**2/(math.hypot(x,2*k*s)+x)
    return (coion+x) + coion - 2*s


def membrane(r: Rng, mode: str) -> dict:
    x,k,s = r.randint(4,12),r.randint(2,6)/5,r.randint(3,8)
    salt=s*r.choice([1.5,2,2.5])
    co=(math.hypot(x,2*k*s)-x)/2
    row=problem("chemistry","chem-donnan-partition",
        "Derive the osmotic-pressure difference divided by RT in x,k,s for the fixed-charge model. Infer x and k from both ion readings and predict that pressure difference at the new bath concentration. Compare the two charge models using the independent control. "+DECIDE,
        (f"In a synthetic negatively charged gel at bath monovalent salt s={s} mM, cations measure {co+x:.12g} and anions {co:.12g} mM internally. Both candidates agree at this calibration.",
         "The mobile ions obey c_plus*c_minus=(k*s)^2 and c_plus-c_minus=x, where x is the magnitude of the fixed negative charge concentration. The outside bath contains two mobile species at s. Consider mobile-ion osmotic terms only and neglect swelling.",
         f"At the new bath concentration s={salt} mM, fixed gel volume is independently verified. A charge titration measures the magnitude of fixed negative charge per gel volume."),
        [(x,"mM",.002),(k,"ratio",.002),(osmotic(x,k,salt),"mM",.002)],
        "Subtract the calibration concentrations to get x and take the square root of their product divided by s for k. The sum of the physical roots is sqrt(x²+4k²s²). Subtract the two bath species. The titration independently tests the fixed-charge assumption.",
        ("Use electroneutrality and ion-product equilibrium with physical roots.","Distinguish mobile osmoles from fixed polymer charge.","Test charge regulation independently at constant gel volume and pH."),
        "x k s","sqrt(x**2+4*k**2*s**2)-2*s",[[r.uniform(1,15),r.uniform(.2,1.5),r.uniform(.5,15)] for _ in range(8)],osmotic)
    return control(row,r,mode,("charge magnitude stays at its calibrated value",x),
                   ("charge magnitude scales as the square root of bath salt relative to the calibration",x*math.sqrt(salt/s)),"mM")


def product(a: float, b: float, t: float) -> float:
    remaining = math.exp(-a*t)
    intermediate = a*t*remaining if a==b else a*remaining*(-math.expm1(-(b-a)*t))/(b-a)
    return 1-remaining-intermediate


def sequence(r: Rng, mode: str) -> dict:
    a,b,t=r.randint(1,5)/5,r.randint(8,16)/5,r.randint(2,8)/4
    row=problem("chemistry","chem-sequential-rate-order",
        "Derive the terminal fraction C(t) in a,b,t for distinct first-order rates and give the equal-rate limit in words. Infer the slower and faster rates from early derivatives. Predict C at the control time and use the separate B reading to test rate order. "+DECIDE,
        (f"For the irreversible ideal sequence A→B→C starting with pure A of unit concentration, C''(0)={a*b:.12g} min^-2 and C'''(0)={-a*b*(a+b):.12g} min^-3 from a fitted early-time series.",
         "Rates are a for A→B and b for B→C. Total normalized concentration is one; only the terminal signal was monitored during calibration.",
         f"At t={t} min, a second method resolves the intermediate B and measures its fraction of the initial concentration."),
        [(a,"min^-1",.002),(b,"min^-1",.002),(product(a,b,t),"fraction",.001)],
        "Solve A first, use an integrating factor for B, then apply conservation for C. The derivative pair determines the rate sum and product. C is invariant to exchange; at equality it is 1−(1+at)exp(−at).",
        ("Derive C and its repeated-rate limit.","Recover both rates and explain terminal-signal nonidentifiability.","Compute intermediate fractions for each assignment and propose a second-time control."),
        "a b t","1-(b*exp(-a*t)-a*exp(-b*t))/(b-a)",
        [[r.uniform(.1,.9),r.uniform(1.2,3.5),r.uniform(.15,3)] for _ in range(4)]+
        [[r.uniform(1.2,3.5),r.uniform(.1,.9),r.uniform(.15,3)] for _ in range(4)],product)
    return control(row,r,mode,("the first reaction is slower",1-math.exp(-a*t)-product(a,b,t)),
                   ("the first reaction is faster",1-math.exp(-b*t)-product(b,a,t)),"fraction")


def bubble(a: float, x: float, p: float, q: float) -> float:
    # Numerically differentiate extensive excess free energy with respect to each amount.
    def excess(n: float,m: float) -> float:
        return a*n*m/(n+m)
    delta=1e-5
    first=(excess(x+delta,1-x)-excess(x-delta,1-x))/(2*delta)
    second=(excess(x,1-x+delta)-excess(x,1-x-delta))/(2*delta)
    return x*p*math.exp(first)+(1-x)*q*math.exp(second)


def vapor(r: Rng, mode: str) -> dict:
    a,x,p,q=r.randint(5,14)/10,r.randint(2,5)/10-0.10,r.randint(9,18)*5,r.randint(4,7)*5
    mid=(p+q)*math.exp(a/4)/2
    genuine=bubble(a,x,p,q)
    artifact=(x*p+(1-x)*q)*math.exp(a*x*(1-x))
    row=problem("chemistry","chem-gibbs-duhem-control",
        "Using partial molar derivatives, derive the thermodynamic model's bubble pressure in a,x,p,q. Infer a from calibration, predict total pressure at the new x, and predict the vapor mole fraction of species 1 there. Assess a rival pressure readout with the control. "+DECIDE,
        (f"At fixed temperature pure saturation pressures are p={p} and q={q} kPa. At liquid x=0.5, the bubble pressure is {mid:.12g} kPa. Vapor is ideal; pressure corrections to liquid chemical potentials are negligible.",
         "Per mole, excess Gibbs energy divided by RT equals a*x*(1-x), x the fraction of species 1. Obtain ln(gamma_i) by differentiating total excess G/RT with respect to n_i at fixed other amount. Partial pressures obey modified Raoult's law.",
         f"A repeat pressure reading is taken at x={x:.6g}. Both candidate readings reproduce the equimolar calibration and pure endpoints."),
        [(a,"dimensionless",.002),(genuine,"kPa",.02),(x*p*math.exp(a*(1-x)**2)/genuine,"fraction",.002)],
        "Differentiate a*n1*n2/(n1+n2) to obtain the two partial molar excess terms. The common optical or pressure gain can mimic the symmetric calibration. Treat such a gain as an instrument hypothesis; interpreting it as two equal activity coefficients generally violates Gibbs–Duhem.",
        ("Derive both distinct partial molar coefficients.","Calibrate a, predict total pressure and vapor composition.","Evaluate a composition-dependent instrument bias and distinguish it with a vapor composition measurement."),
        "a x p q","x*p*exp(a*(1-x)**2)+(1-x)*q*exp(a*x**2)",[[r.uniform(.1,1.5),r.uniform(.05,.95),r.uniform(30,110),r.uniform(12,50)] for _ in range(8)],bubble)
    return control(row,r,mode,("the pressure sensor reports the thermodynamic bubble pressure",genuine),
                   ("the mixture is ideal and the sensor multiplies its ideal total pressure by exp(a*x*(1-x))",artifact),"kPa")


def pulse(a: float, b: float, c: float, u: float, length: float, v: float) -> float:
    if length == 0:
        return v  # The bypass contains no plates and contributes only external broadening.
    plates=length/(a+b/u+c*u)
    return (length/u)**2/plates+v


def column(r: Rng, mode: str) -> dict:
    a,b,c,v=r.randint(1,5)/10,r.randint(3,10)/4,r.randint(2,8)/10,r.randint(2,9)/10
    first,second=r.randint(4,9),r.randint(15,25)
    # Report only differences. A second-speed intercept would give away the independent control.
    calibration = "; ".join(f"u={u}: {pulse(a,b,c,u,second,v)-pulse(a,b,c,u,first,v):.10g} s^2" for u in (1,2))
    row=problem("chemistry","chem-chromatographic-dispersion",
        "Derive measured temporal variance in a,b,c,u,l,v for a constant detector time variance. Infer b and c, then give the velocity minimizing the column plate height. Use the bypass experiment to distinguish broadening sources. "+DECIDE,
        (f"An inert tracer traverses matched columns l={first} and {second} cm. Measured variance increases from the shorter to the longer column are {calibration}. Certified eddy term a={a} cm.",
         "Column plate height is H=a+b/u+c*u; plate count is l/H. The column's temporal variance is the squared mean residence time divided by plate count. Independent external variance adds. Internal speed u is in cm/s. At each speed external variance is common to the two lengths.",
         f"A zero-column bypass at u=1 cm/s has temporal variance {v} s^2. In a separate bypass run u=2 cm/s. Use the two-length slopes to infer the column terms, regardless of the source of bypass broadening."),
        [(b,"cm^2/s",.002),(c,"s",.002),(math.sqrt(b/c),"cm/s",.002)],
        "Subtract variance readings at the two lengths to cancel external broadening. Multiply each slope by u² to get H. Solve the two equations for b,c and differentiate H. A constant spatial variance maps into time variance proportional to 1/u².",
        ("Convert between spatial and temporal variances with correct units.","Remove common broadening before solving the two measured slopes.","Propose bypass measurements at multiple velocities and distinguish the two variance scalings."),
        "a b c u l v","l*(a+b/u+c*u)/u**2+v",[[r.uniform(.1,1),r.uniform(.3,4),r.uniform(.1,.9),r.uniform(.4,3),r.uniform(3,25),r.uniform(.1,1)] for _ in range(8)],pulse)
    return control(row,r,mode,("the isolated bypass contribution has fixed time variance",v),
                   ("the isolated bypass contribution has fixed spatial variance",v/4),"s^2")


def calibration() -> list[dict]:
    rng=Rng(56425)
    isotope=problem("chemistry","chem-isotope-pairing",
        "Derive the mixed-isotope fraction in p for two independent equivalent sites. Use the mean observed number of heavy atoms to infer p and predict the mixed fraction in the independent model. "+DECIDE,
        ("A stable-isotope tracer has two equivalent sites. Independent calibration of the mean heavy-atom count gives 0.6 per molecule.",
         "In the independent model each site draws from a reservoir with heavy fraction p. A competing model pairs identical isotope labels perfectly while preserving the same marginal p.",
         "A mass measurement resolves the fraction of molecules containing exactly one heavy atom."),
        [(.3,"fraction",.001),(.42,"fraction",.001)],"There are two arrangements with exactly one heavy atom. Both models have mean heavy count 2p; their mixed-isotope yields differ.",
        ("Recover the marginal from the mean.","Count both distinguishable placements.","Design a second enrichment or coincidence measurement."),
        "p","2*p*(1-p)",[[x/16] for x in range(1,9)],lambda p:1-p*p-(1-p)**2)
    calorimetry=problem("chemistry","chem-extensive-mixing-heat",
        "Derive the signed integrated mixing heat in h,n,m for a closed binary liquid. Infer h and predict heat on scaling the batch. Check whether a second calorimeter output supports an extensive chemical contribution. "+DECIDE,
        ("At constant pressure, 2 mol and 6 mol of the pure liquids mixed at the same temperature give 12 kJ excess mixing enthalpy. Ideal mixing enthalpy is zero.",
         "The regular-solution model has molar excess enthalpy h*x*(1-x), where x=n/(n+m). The alternative is a fixed integrated instrument pulse independent of amount.",
         "A second run doubles both quantities, preserving composition, temperature and cell calibration. The reported observable is total integrated heat in the sample-positive sign convention."),
        [(8,"kJ/mol",.001),(24,"kJ",.001)],"Use total moles to convert molar to total enthalpy. The fitted h is 8 and an extensive signal doubles; a fixed blank stays at 12.",
        ("Convert excess molar enthalpy to an extensive observation.","Infer the parameter and scaled heat.","Identify a mass-series or blank control."),
        "h n m","h*n*m/(n+m)",[[2+i,.8+i,5+i/3] for i in range(8)],lambda h,n,m:(n+m)*h*(n/(n+m))*(m/(n+m)))
    return [control(isotope,rng,"A",("the two sites incorporate independently",.42),("all label pairs are identical",0.),"fraction"),
            control(calorimetry,rng,"both",("the signal is extensive",24.),("the pulse is independent of sample size",12.),"kJ")]


def bank(seed: int | None = None) -> list[dict]:
    if seed is None:
        return [dict(row,id=f"cc{i:02d}") for i,row in enumerate(calibration(),1)]
    rng=Rng(seed)
    rows=[]
    for i,make in enumerate((quenching,extraction,membrane,sequence,vapor,column)):
        modes=["A","B","both","neither","AB"[i%2]]
        rng.shuffle(modes)
        used=set()
        for mode in modes:
            while True:
                row=make(rng,mode)
                # Ensure five different calibrations even if two draws share a physical parameter set.
                signature=row["evidence"][0]["text"]
                if signature not in used:
                    used.add(signature)
                    rows.append(row)
                    break
    rng.shuffle(rows)
    return [dict(row,id=f"ch{i:03d}") for i,row in enumerate(rows,1)]


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--public",action="store_true")
    mode.add_argument("--private",action="store_true")
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    if args.private:
        write_private_bank(args.out,bank(secrets.randbits(256)))
    else:
        write_rows(args.out,bank())
