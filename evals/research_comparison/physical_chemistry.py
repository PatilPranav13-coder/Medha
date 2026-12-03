"""Generate private physical-chemistry cases for the paired research protocol."""
from __future__ import annotations

import argparse
import math
import random
import secrets
from pathlib import Path

from .cases import write_private_bank
from .derivation_problems import problem

R = 8.314462618  # J/(mol K)


def log_equilibrium(t: float, t0: float, h: float, c: float, k0: float) -> float:
    """Numerically integrate van 't Hoff for a reference independent of the submitted law."""
    n = 128
    step = (t - t0) / n

    def slope(temp: float) -> float:
        return (h + c * (temp - t0)) / (R * temp**2)

    weighted = sum((4 if i % 2 else 2) * slope(t0 + i * step) for i in range(1, n))
    return math.log(k0) + step * (slope(t0) + weighted + slope(t)) / 3


def equilibrium(r: random.Random) -> dict:
    t0 = r.randint(288, 307)
    h, c = 100 * r.randint(-140, -65), r.choice([-1, 1]) * r.randint(35, 95)
    k0 = r.randint(12, 37) / 10
    cold, hot, check = t0 - 28, t0 + 32, t0 + 52
    predictions = [math.exp(log_equilibrium(t, t0, h, c, k0)) for t in (cold, hot, check)]
    probes = [[r.uniform(265, 355), r.uniform(285, 310), r.uniform(-15000, 18000),
               r.uniform(-100, 110), r.uniform(.6, 4)] for _ in range(8)]
    return problem(
        "chemistry", "chem-vanthoff-curvature",
        "Derive ln K(t) using t,t0,h,c,k0, where h is the enthalpy at t0, c is the constant "
        "heat-capacity change and k0=K(t0). Infer h and c from the observations, then predict K at the "
        "reserved temperature. Explain how residual curvature can distinguish this law from constant enthalpy.",
        (f"An ideal solution at t0={t0} K has dimensionless K={k0}. At {cold} and {hot} K, "
         f"K is {predictions[0]:.10f} and {predictions[1]:.10f}, respectively.",
         f"At fixed pressure d(ln K)/dT=H(T)/(R T^2), dH/dT=c, and R={R} J/(mol K). "
         "Treat the stated observations as exact to their shown precision.",
         f"The reserved temperature is {check} K. A competing fit assumes constant enthalpy. "
         "Explain why two temperatures alone cannot establish whether c differs from zero."),
        [(h, "J/mol", .5), (c, "J/(mol*K)", .05), (predictions[2], "1", .0005)],
        "Integrate H(T)=h+c(T−t0) divided by R*T². Subtract ln k0 from each measured log K "
        "and solve the two linear equations for h and c. In 1/T a constant enthalpy gives a straight "
        "line, and two points always define one. Test a third temperature with uncertainty bounds.",
        ("Integrate both thermodynamic identities with a dimensionless logarithm.",
         "Solve the two-parameter inverse problem and predict the reserved equilibrium.",
         "Describe temperature coverage and uncertainty needed to reject constant enthalpy."),
        "t t0 h c k0", f"log(k0)+((h-c*t0)*(1/t0-1/t)+c*log(t/t0))/{R}", probes, log_equilibrium)


def vapour(x: float, a: float, p: float, q: float) -> float:
    # The vapour odds equal the ratio of the partial pressures.
    return 1 / (1 + (1-x)*q/(x*p)*math.exp(a*(2*x-1)))


def azeotrope(r: random.Random) -> dict:
    a, q = r.randint(11, 18)/10, r.randint(38, 65)
    p, x = q * r.uniform(1.22, 1.58), r.randint(18, 38)/100
    p = round(p, 4)
    target = r.randint(60, 85)/100
    azeo = (1 + math.log(p/q)/a)/2
    pressure = p * math.exp(a*(1-azeo)**2)
    probes = [[r.uniform(.04, .96), r.uniform(.1, 1.9), r.uniform(38, 90), r.uniform(30, 85)]
              for _ in range(8)]
    return problem(
        "chemistry", "chem-vapour-equilibrium",
        "Derive the general vapour mole fraction of component 1 using x,a,p,q. "
        "Recover a, find the interior azeotropic liquid mole fraction and pressure, then predict the "
        "vapour mole fraction in the reserved vial. Give the condition for an interior azeotrope.",
        (f"Isothermal pure-component saturation pressures p={p} and q={q} kPa. At liquid mole "
         f"fraction x={x}, vapour mole fraction y1={vapour(x,a,p,q):.10f}.",
         "Assume one homogeneous liquid and an ideal vapour. The molar excess Gibbs energy divided by RT "
         "is a*x*(1-x). The log activity coefficient of each component is the corresponding partial "
         "molar excess Gibbs energy divided by RT. Partial pressure equals x_i*gamma_i*p_i^sat.",
         f"The reserved vial has x={target}. Derive both activity coefficients by differentiating the "
         "total excess Gibbs energy. State a composition measurement that would challenge this model."),
        [(a, "1", .002), (azeo, "1", .001), (pressure, "kPa", .03), (vapour(target,a,p,q), "1", .001)],
        "Differentiating nG^E/(RT) gives ln gamma1=a(1−x)² and ln gamma2=ax². "
        "Subtract the ideal log odds from the measured vapour log odds and divide by 1−2x. "
        "At an interior azeotrope gamma1*p=gamma2*q. For positive a this requires |ln(p/q)|<a. "
        "Test the vapour composition at another liquid composition or measure the bubble pressure.",
        ("Derive both partial molar properties and connect them to the vapour odds.",
         "Find the physical azeotrope, its pressure and the reserved composition.",
         "Give the existence condition and a measurement that could falsify the one-parameter model."),
        "x a p q", "x*p*exp(a*(1-x)**2)/(x*p*exp(a*(1-x)**2)+(1-x)*q*exp(a*x**2))", probes, vapour)


def line(w: float, a: float, s: float, n: float, b: float) -> float:
    def term(level: float) -> float:
        return w*s*(level+.5) - a*s*s*(level+.5)**2
    return term(n+1) - term(n) + b


def isotope(r: random.Random) -> dict:
    w, a, b = r.randint(1300, 2300), r.randint(10, 27), r.randint(-18, 24)
    s, target = r.choice([.72, .76, .80, .84]), r.choice([.87, .91, .95])
    probes = [[r.uniform(1100, 3000), r.uniform(6, 35), r.uniform(.65, 1.05), r.randrange(5),
               r.uniform(-25, 30)] for _ in range(8)]
    return problem(
        "chemistry", "chem-isotope-spectrum",
        "Derive the measured n to n+1 transition in w,a,s,n,b. Infer the reference harmonic "
        "wavenumber w, anharmonicity a and detector offset b. Predict the reserved isotopologue line. "
        "Explain what remains unidentified with any number of adjacent lines from the reference alone.",
        (f"For the reference s=1, the 0→1 and 1→2 lines read {line(w,a,1,0,b):.5f} and "
         f"{line(w,a,1,1,b):.5f} cm^-1. A second isotopologue with s={s} reads {line(w,a,s,0,b):.6f} cm^-1 for 0→1.",
         "The level term values in cm^-1 are w*s*(n+1/2) minus a*s²*(n+1/2)². Here s is the "
         "square root of reference reduced mass divided by isotopologue reduced mass. The instrument adds "
         "the same unknown offset b to every measured transition.",
         f"The reserved spectrum has s={target}. Predict its 2→3 line including detector offset. "
         "Describe a calibration that would test the assumption that b is common across all spectra."),
        [(w, "cm^-1", .05), (a, "cm^-1", .02), (b, "cm^-1", .05), (line(w,a,target,2,b), "cm^-1", .05)],
        "Subtract adjacent term values. Reference line spacing gives 2a. All reference lines constrain "
        "w+b. After removing the anharmonic shift, differencing the two isotopologues isolates w via "
        "the change in s. Monitor an independent standard in both scans to check offset drift.",
        ("Difference the level energies and apply the detector shift once.",
         "Separate all three parameters using isotope substitution and predict the held-out transition.",
         "Identify the w+b degeneracy and propose a common calibration check."),
        "w a s n b", "w*s-2*a*s**2*(n+1)+b", probes, line)


def moments(r: random.Random) -> tuple[float, float, float]:
    # Per-step attenuations give distinct positive diffusivities in the sampled range.
    return r.uniform(.20,.48), r.uniform(.65,.88), r.uniform(.25,.72)


def signal(fast: float, slow: float, weight: float, k: int) -> float:
    return weight*fast**k + (1-weight)*slow**k


def diffusion(r: random.Random) -> dict:
    fast, slow, weight = moments(r)
    interval = r.choice([.4, .5, .65, .8])
    measured = [signal(fast,slow,weight,k) for k in range(1,5)]
    # Fourth moments come from fresh physical mixtures. Each law input consists only of the first three.
    mixtures = [moments(r) for _ in range(8)]
    probes = [[signal(*mix,k) for k in (1,2,3)] for mix in mixtures]
    fourth = {tuple(point): signal(*mix,4) for point,mix in zip(probes,mixtures,strict=True)}
    return problem(
        "chemistry", "chem-diffusion-mixture",
        "Derive a law for the fourth normalized echo from u,v,w (the first three echoes) by eliminating "
        "the two attenuation factors and mixture weight. Recover both diffusivities (fast first), "
        "the fast fraction, and predict the fourth echo. Identify an experimental regime where this inversion fails.",
        (f"Diffusion NMR gives normalized echoes S0=1, S1={measured[0]:.11f}, S2={measured[1]:.11f}, "
         f"S3={measured[2]:.11f}. The k-th diffusion weighting is k times {interval} ms/um^2.",
         "Each non-exchanging population contributes its initial signal fraction times exp(−weighting*D). "
         "All echoes have the same relaxation weighting. Diffusivities in um^2/ms are distinct and positive.",
         "The two single-step attenuation factors are roots of one quadratic. Use the corresponding "
         "two-term recurrence on successive echoes. Explain how a near-zero moment determinant "
         "affects inference and propose an independent check on the two-population interpretation."),
        [(-math.log(fast)/interval, "um^2/ms", .004), (-math.log(slow)/interval, "um^2/ms", .004),
         (weight, "1", .001), (measured[3], "1", .0002)],
        "For roots f,s the recurrence has coefficients A=f+s and B=f*s with S(k+2)=A*S(k+1)−B*S(k). "
        "A=(w−u*v)/(v−u²), B=A*u−v. Solve the quadratic and use u to recover the fast weight. "
        "The determinant vanishes for equal rates or a single population. Test the inferred mixture "
        "at independent weightings and vary diffusion time to probe exchange.",
        ("Eliminate latent rates without assuming a single exponential.",
         "Choose and label physical roots, transform units, recover the fraction and forecast the next echo.",
         "Explain the degeneracy and distinguish a predictive check from calibration."),
        "u v w", "v**2+(w-u*v)**2/(v-u**2)", probes, lambda u,v,w: fourth[u,v,w])


def residual_sd(t: float, sigma: float) -> float:
    # Contrast variances come from independent reading errors. The shared offset cancels.
    coeffs = [(t-1)*(t-2)/2, -t*(t-2), t*(t-1)/2]
    return sigma * math.sqrt(1 + sum(weight**2 for weight in coeffs))


def osmometry(r: random.Random) -> dict:
    h = r.choice([1.5, 2, 2.5])
    mass, virial, offset = r.randint(3500, 9200), r.uniform(.015,.048), r.uniform(-.06,.09)
    sigma = r.choice([.002, .003, .004])
    z = r.choice([-3.4,-1.2,1.5,3.1])
    def reading(c: float) -> float:
        return offset + 1000*c/mass + virial*c*c
    observed = reading(3*h) + z*residual_sd(3,sigma)
    probes = [[r.uniform(.2,3.8), r.uniform(.001,.03)] for _ in range(8)]
    return problem(
        "chemistry", "chem-osmometry-covariance",
        "Derive the standard deviation of a new observation minus a quadratic prediction, using "
        "t (new concentration divided by h) and sigma (independent reading SD). From the calibration "
        "report molar mass, second coefficient, held-out residual SD and signed standardized residual. "
        "Apply the preregistered decision rule.",
        (f"Polymer concentrations 0, h={h} and 2h g/L give respective reduced osmotic pressures "
         f"{reading(0):.9f}, {reading(h):.9f}, {reading(2*h):.9f} mmol/L. "
         "The mean is offset + 1000*c/M + B*c², where M is in g/mol.",
         f"All four readings contain a common random zero shift of SD 0.05 mmol/L plus independent "
         f"errors of SD sigma={sigma} mmol/L. Concentrations are exact. Estimate the quadratic "
         "by interpolation through the three calibration readings.",
         f"A fourth reading at 3h is {observed:.9f} mmol/L. Flag |z|>2. Explain what would change "
         "in the residual variance if the fourth reading used an independently re-zeroed instrument."),
        [(mass,"g/mol",2), (virial,"mmol*L/g^2",.0001), (residual_sd(3,sigma),"mmol/L",.0001), (z,"1",.01)],
        "Recover B by the second finite difference divided by 2h² and subtract the quadratic term "
        "to recover the linear slope 1000/M. Quadratic interpolation weights sum to one at every t. "
        "The shared zero therefore cancels. At 3h the weights are 1,−3,3, giving residual variance "
        "20*sigma². Independent zeros of the same SD add two zero-shift variances to the contrast. "
        f"The signed z is {z:g}, which {'triggers' if abs(z)>2 else 'passes'} the threshold.",
        ("Fit both physical coefficients with unit conversions and extrapolate the withheld reading.",
         "Derive interpolation weights and propagate the full covariance of the signed residual.",
         "Apply the two-sided decision threshold and handle independently re-zeroed instruments."),
        "t sigma", "sigma*sqrt(1+((t-1)*(t-2)/2)**2+(t*(t-2))**2+(t*(t-1)/2)**2)", probes, residual_sd)


FAMILIES = (equilibrium, azeotrope, isotope, diffusion, osmometry)


def bank(seed: int, variants: int = 6) -> list[dict]:
    if not 1 <= variants <= 20:
        raise ValueError("Choose 1 to 20 instances per family")
    rng = random.Random(seed)
    cases = []
    for make in FAMILIES:
        seen = set()
        while len(seen) < variants:
            row = make(rng)
            key = tuple(e["text"] for e in row["evidence"])
            if key not in seen:
                seen.add(key)
                cases.append(row)
    rng.shuffle(cases)
    return [dict(row, id=f"chem{i:03d}") for i, row in enumerate(cases, 1)]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--variants", type=int, default=6)
    args = cli.parse_args()
    write_private_bank(args.out, bank(secrets.randbits(256), args.variants))
