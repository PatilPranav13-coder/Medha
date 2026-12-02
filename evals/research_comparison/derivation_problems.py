"""Blinded scientific model identification with withheld operating points."""
from __future__ import annotations

import argparse
import math
import random
import secrets
from collections.abc import Callable
from pathlib import Path

from .cases import write_private_bank
from .inverse_problems import Result, case
from .laws import SYNTAX
from .protocol import write_rows

Rng = random.Random


def problem(field: str, family: str, task: str, exhibits: tuple[str, str, str],
            results: list[Result], argument: str, criteria: tuple[str, str, str],
            variables: str, law: str, settings: list[list[float]], oracle: Callable[..., float]) -> dict:
    row = case("der-" + family, field, task + " " + SYNTAX, exhibits, results, argument + "\nLAW: " + law, criteria)
    row["checks"]["law"] = {"variables": variables.split(),
                            "probes": [{"at": x, "value": oracle(*x)} for x in settings]}
    return row


def modes(r: Rng) -> dict:
    a, g, offset = r.randint(16, 45), r.randint(2, 7), r.randint(3, 14)

    def lower(u: float, v: float, g: float) -> float:
        upper = (u + v) / 2 + math.hypot((u - v) / 2, g)
        return (u * v - g * g) / upper

    return problem("physics", "avoided-crossing",
        "Derive the lower squared angular frequency as a function of u,v,g. Infer |g| and predict the lower squared frequency for the detuned sample. Discuss whether the sign of g can be recovered.",
        (f"The symmetric dynamical matrix has diagonal entries u,v and off-diagonal g, all in s^-2. At u=v={a} its measured eigenvalues are {a-g} and {a+g} s^-2.",
         f"The detuned sample has u={a}, v={a+offset}, with identical coupling. The reported observations are eigenvalues, already squared frequencies.",
         "Only eigenvalues have been measured. Propose a phase-referenced measurement and state what convention it requires."),
        [(g,"s^-2",0.01),(lower(a,a+offset,g),"s^-2",0.01)],
        "Set the characteristic determinant to zero and take the smaller root. Half the resonant separation is |g|. Flipping one basis coordinate reverses g and preserves both eigenvalues.",
        ("Derive the secular equation and choose the lower root.", "Invert the resonance splitting and predict the detuned value.",
         "Identify basis-sign ambiguity and specify a relative phase reference for an eigenvector measurement."),
        "u v g","(u+v-sqrt((u-v)**2+4*g**2))/2",
        [[r.uniform(12,40),r.uniform(12,40),r.uniform(-8,8)] for _ in range(8)],lower)


def blur(r: Rng) -> dict:
    d, v, e = r.randint(2,9)/2, r.randint(1,7)/2, r.choice([3,6,9])
    t = e + r.randint(3,9)

    def observed(d: float, v: float, t: float, e: float) -> float:
        # Integrals of the Brownian covariance kernel over each of two disjoint windows.
        first, second, covariance = 2*d*e/3, 2*d*(t+e/3), d*e
        return first + second - 2*covariance + 2*v

    return problem("physics","camera-blur",
        "Starting from the given covariance, derive the variance of the difference of two recorded positions using d,v,t,e. Infer d and v, then predict the variance for the new camera setting. Propose a check separating localization from blur.",
        (f"Each camera position is a boxcar mean over exposure e={e} s plus independent zero-mean noise of variance v. For lags {t} and {t+6} s the observed displacement variances are {observed(d,v,t,e):.8f} and {observed(d,v,t+6,e):.8f} um^2.",
         "In one dimension X starts at zero and Cov(X(s),X(z))=2*d*min(s,z). The lag t measures separation of exposure starts, with t>=e.",
         f"Use exposure e={e+3} s and lag t={t+9} s for the prediction. A student interprets the zero-lag intercept of the nonoverlap fit as twice v."),
        [(d,"um^2/s",0.005),(v,"um^2",0.005),(observed(d,v,t+9,e+3),"um^2",0.01)],
        "Integrate the two variances and subtract twice the cross covariance. The lag slope is 2d and the fitted intercept is 2v−2de/3; vary exposure or image a fixed bead.",
        ("Evaluate the window integrals, including their covariance.", "Separate d and v before predicting the changed exposure.",
         "Identify the nonoverlap domain and distinguish the fitted intercept from independent localization noise."),
        "d v t e","2*d*(t-e/3)+2*v",[[r.uniform(.2,5),r.uniform(.1,2),r.uniform(6,10),r.uniform(.1,5)] for _ in range(8)],observed)


def bound(b: float, t: float, k: float) -> float:
    lo, hi = 0., min(b,t)
    for _ in range(64):
        x = (lo+hi)/2
        if (b-x)*(t-x) > k*x:
            lo = x
        else:
            hi = x
    return (lo+hi)/2


def depletion(r: Rng) -> dict:
    x, free, vacant = r.randint(2,9), r.randint(3,13), r.randint(2,9)
    b, t, k = vacant+x, free+x, vacant*free/x
    return problem("chemistry","finite-dye-reservoir",
        "Derive the equilibrium bound dye concentration from b,t,k and justify the physical root. Infer k, predict bound dye after diluting both totals twofold, and determine the direction of error from treating total dye as free dye.",
        (f"A passive sorbent has total binding site concentration b={b} uM and total dye t={t} uM. Bound dye x={x} uM at equilibrium.",
         "Each site binds one dye. Dissociation constant k is free sites times free dye divided by bound dye. Activity coefficients are one.",
         "Equal-volume dilution with pure solvent halves both analytical totals. Temperature is fixed. Design a measurement at fixed total dye that distinguishes depletion from a fixed free reservoir."),
        [(k,"uM",0.01),(bound(b/2,t/2,k),"uM",0.01)],
        "Use free sites b−x and free dye t−x. The smaller quadratic root is in [0,min(b,t)]. Using total dye in the isotherm overpredicts binding. Measure supernatant dye while varying site concentration.",
        ("Apply both conservation laws and select a feasible root.", "Recover dissociation constant and solve the diluted equilibrium.",
         "Give the sign of the approximation bias and a measurement distinguishing models."),
        "b t k","2*b*t/(b+t+k+sqrt((b+t+k)**2-4*b*t))",
        [[r.uniform(.3,30),r.uniform(.3,30),r.uniform(.2,18)] for _ in range(8)],bound)


def recycle_value(k: float, a: float, b: float, r: float) -> float:
    outlet = 0.
    for _ in range(150):
        first = ((1-r)+r*outlet)/(1+k*a)
        outlet = first/(1+k*b)
    return outlet


def recycle(rng: Rng) -> dict:
    k, a, b, fraction = rng.randint(2,13)/10,rng.randint(2,6),rng.randint(3,8),rng.randint(2,7)/10
    return problem("chemistry","dye-recycle",
        "Derive the steady outlet/fresh concentration ratio in k,a,b,r. Recover k from calibration and recover recycle fraction r from the second observation. Predict outlet/fresh with that fraction and half the second tank residence time.",
        (f"Benign dye fades by first-order relaxation in two ideal stirred tanks. In a calibration with r=0 and both residence times 1 min, outlet/fresh is {recycle_value(k,1,1,0):.10f}.",
         f"For a={a} min and b={b} min the outlet/fresh ratio is {recycle_value(k,a,b,fraction):.10f}. A fraction r of the mixed inlet flow is downstream effluent. Fresh dye concentration is fixed.",
         "Residence times refer to total internal flow. Explain how to check this convention and why a fresh-feed residence time would change the model."),
        [(k,"min^-1",0.002),(fraction,"fraction",0.002),(recycle_value(k,a,b/2,fraction),"ratio",0.001)],
        "Use the steady tank balances and the inlet mixing equation. Infer k from the positive square root of the no-recycle attenuation. Measure circulating flow to test the assumed internal residence time.",
        ("Eliminate mixer and tank concentrations.", "Invert the two calibrations and predict the modified setup.", "Distinguish the flow definitions with a feasible measurement."),
        "k a b r","(1-r)/((1+k*a)*(1+k*b)-r)",[[rng.uniform(.05,1.2),rng.uniform(.2,5),rng.uniform(.2,7),rng.uniform(.05,.8)] for _ in range(8)],recycle_value)


def stiffness(c: float, h: float, p: float, load: float) -> float:
    coupling = math.sqrt(h*p)
    field = -coupling/(p+load)  # Apply unit strain and eliminate electric field using the load equation.
    return c-coupling*field


def ceramic(r: Rng) -> dict:
    c,h,p,load = r.randint(30,85),r.randint(4,22),r.randint(2,10),r.randint(2,8)
    return problem("materials","shunted-ceramic",
        "Derive effective stress/strain in c,h,p,l with h the open-minus-short stiffness. Infer p and |e|; predict stiffness at double the finite load. Is the polarity of e identifiable?",
        (f"All quantities use one consistent normalized unit system. Shorted stiffness is {c}, open stiffness {c+h}, and stiffness with load l={load} is {stiffness(c,h,p,load):.10f}.",
         "Small-signal constitutive equations are stress=c*strain-e*field and charge=e*strain+p*field. The load imposes charge=-l*field. An open circuit has l=0 and a short fixes field=0.",
         "Only positive real stiffness data have been recorded. Propose a signed electrical measurement with a specified mechanical loading and electrode convention."),
        [(p,"normalized",0.01),(math.sqrt(h*p),"normalized",0.01),(stiffness(c,h,p,2*load),"normalized",0.01)],
        "Eliminate field at fixed strain. The stiffness excess is e²/(p+l) and h=e²/p. Stiffness alone is invariant under e→−e. Signed short-circuit charge under known strain fixes polarity relative to the chosen electrodes.",
        ("Derive the finite-load modulus and both limits.", "Identify p and coupling magnitude and predict a third load.", "Exhibit the sign ambiguity and a signed independent test."),
        "c h p l","c+h*p/(p+l)",[[r.uniform(20,80),r.uniform(2,20),r.uniform(1,9),r.uniform(.1,14)] for _ in range(8)],stiffness)


def compliance(a: float, m: float, s: float, t: float) -> float:
    equilibrium, initial = 1/m, 1/a
    return initial+(equilibrium-initial)*(-math.expm1(-t/(s*a/m)))


def creep(r: Rng) -> dict:
    m = r.randint(3,12)
    a,s,t = m+r.randint(5,18),r.randint(2,12),r.randint(4,25)
    return problem("materials","creep-relaxation-duality",
        "Derive unit-step creep compliance using a,m,s,t, where s is the stress-relaxation time. Infer the creep retardation time, predict the compliance at the requested time, and assess taking the reciprocal of the relaxation curve.",
        (f"At unit step strain, initial modulus a={a} MPa and equilibrium modulus m={m} MPa. Half of the excess relaxation stress remains after {s*math.log(2):.10f} s.",
         "An equilibrium spring is parallel to one Maxwell branch (spring and dashpot in series). Stress adds in parallel; strain adds in series. Loading steps are instantaneous.",
         f"In a separate stress-controlled test, read compliance at t={t} s. Give a transient test that discriminates the reciprocal shortcut from your constitutive model."),
        [(s*a/m,"s",0.01),(compliance(a,m,s,t),"MPa^-1",0.0001)],
        "Write Maxwell branch stress as total stress minus m times strain. During a constant stress hold, eliminating its derivative gives a first-order creep ODE with time s*a/m and instantaneous compliance 1/a. The reciprocal shortcut shares the endpoints.",
        ("Derive the stress-hold ODE and initial jump.", "Distinguish the two time constants and use the half-excess calibration.", "Describe a transient measurement and explain why endpoints cannot decide."),
        "a m s t","1/m-(1/m-1/a)*exp(-t*m/(s*a))",
        [[(m0:=r.uniform(2,10))+r.uniform(4,16),m0,r.uniform(2,15),r.uniform(.3,25)] for _ in range(8)],compliance)


def step(p: float, k: float, tau: float, t: float) -> float:
    pole = (1+k*p)/tau
    return k*p/tau * (-math.expm1(-pole*t))/pole


def feedback(r: Rng) -> dict:
    p,k,tau,t = r.randint(3,15)/5, r.randint(1,4), r.randint(4,18), r.randint(1,8)
    return problem("engineering","feedback-identifiability",
        "Derive the measured response to a unit reference step in p,k,tau,t where p is plant gain times sensor gain. Infer p and tau, predict z at the new gain and time, and give two distinct plant/sensor pairs fitting all observations.",
        (f"At controller gain k={k}, measured steady z={k*p/(1+k*p):.10f}. An exponential fit gives a time constant of {tau/(1+k*p):.10f} s. Initially y=0.",
         "Plant: tau*dy/dt+y=b*u. Sensor: z=s*y. Controller: u=k*(reference-z). Only z and the reference are observed; b,s and tau are positive.",
         f"The new gain is {k+1} and t={t} s after a unit step. State which independent calibration would recover the individual gains."),
        [(p,"ratio",0.002),(tau,"s",0.01),(step(p,k+1,tau,t),"ratio",0.002)],
        "Substitute z=s*y to obtain a first-order ODE for z. Steady gain fixes p; the pole then fixes tau. Any b,s rescaling by reciprocal factors is observationally equivalent unless true y is measured independently.",
        ("Derive step gain and pole from the closed loop.", "Invert the measured steady and transient characteristics.", "Construct two equal-product gain pairs and specify an independent measurement."),
        "p k tau t","k*p/(1+k*p)*(1-exp(-(1+k*p)*t/tau))",[[r.uniform(.3,3),r.uniform(.2,4),r.uniform(2,20),r.uniform(.1,8)] for _ in range(8)],step)


def high_voltage(e: float, r: float, p: float) -> float:
    lo, hi = e/2, e
    for _ in range(64):
        v = (lo+hi)/2
        if v*(e-v)/r > p:
            lo=v
        else:
            hi=v
    return (lo+hi)/2


def feeder(rng: Rng) -> dict:
    e,r = rng.randint(9,24),rng.randint(2,8)/2
    limit = e**2/(4*r)
    frac = rng.randint(5,9)/10
    settings=[]
    for _ in range(8):
        voltage,resistance = rng.uniform(5,25),rng.uniform(.5,4)
        settings.append([voltage,resistance,rng.uniform(.1,.97)*voltage**2/(4*resistance)])
    return problem("engineering","static-voltage-fold",
        "Derive the locally stable positive equilibrium voltage in e,r,p below the fold. Compute the fold power and the stable voltage for the second load. Explain what fails above the fold and how to test the load model near it.",
        (f"An isolated low-voltage bench supply has e={e} V and r={r} ohm series resistance. The output capacitor C is positive.",
         "The ideal load draws constant power p. Charge balance is C*dV/dt=(e-V)/r-p/V, with V>0.",
         f"A second setting requests p={frac*limit:.10f} W. At high current a real electronic load may switch to constant current. Describe a discriminating measurement."),
        [(limit,"W",0.01),(high_voltage(e,r,frac*limit),"V",0.01)],
        "The power curve V(e−V)/r peaks at e/2. Linearization at equilibrium gives slope (e−2V)/(rV), negative only on the upper branch. Above the fold no positive constant-power equilibrium exists; measure I versus V for the load.",
        ("Locate the turning point with units.", "Choose the upper root using dynamic stability, not just positivity.", "Identify model limits and a current/voltage falsification test."),
        "e r p","(e+sqrt(e**2-4*r*p))/2",settings,high_voltage)


def calibration() -> list[dict]:
    return [
        problem("physics","lens-positions","Derive focal length in L,d. Find f and predict the lens displacement for L=125 cm using that f. State the condition for two distinct positions.",
                ("Object and screen are L=100 cm apart. A thin lens gives two focused positions separated by d=60 cm.",
                 "Use 1/f=1/u+1/v and u+v=L. Swapping u and v gives the other position.",
                 "A colleague claims two distinct settings exist for every positive L. Test the limiting configuration."),
                [(16,"cm",.01),(math.sqrt(125*(125-64)),"cm",.01)],
                "Substitution yields f=uv/L. The two distances are (L±d)/2. At L=4f the roots coincide.",
                ("Derive the law from the conjugate distances.","Invert the law for a second baseline.","State the discriminant condition."),
                "l d","(l**2-d**2)/(4*l)",[[65+i*3,8+2*i] for i in range(8)],
                lambda length,d: ((length+d)/2)*((length-d)/2)/length),
        problem("chemistry","dark-current","Derive natural-log absorbance in i0,i,b. Compute it for the calibration, then predict measured intensity for twice the optical path. Explain how to test the dark-offset hypothesis.",
                ("A blank reads i0=105 counts. The sample reads i=30 counts. A shuttered measurement gives additive background b=5 counts.",
                 "Offset-free transmission is the ratio of sample to blank optical intensity. Natural-log absorbance adds for successive identical paths.",
                 "The background is added once by the detector, independent of path length. Design a shuttered repeat."),
                [(math.log(4),"Np",.002),(11.25,"counts",.01)],"Remove the common offset before taking the logarithm. Doubling path squares the transmission, then add one detector background.",
                ("Identify the subtraction before the logarithm.","Transform transmission on doubling the path.","Propose a dark measurement."),
                "i0 i b","log((i0-b)/(i-b))",[[110+i,18+2*i,2+i/4] for i in range(8)],lambda i0,i,b: math.log(i0-b)-math.log(i-b)),
        problem("materials","fixture-compliance","Derive elastic modulus from l1,l2,i,s1,s2 where i is second moment. Calculate modulus and fixture compliance; propose a test of the elastic assumption.",
                ("Three-point bending of matched beams gives compliances s1=0.12 and s2=0.82 mm/N at lengths l1=20 and l2=40 mm. The second moment i is 10 mm^4.",
                 "Measured compliance is an additive constant fixture compliance plus L^3/(48*E*i) for a simply supported beam under central load.",
                 "A third beam length is available. Explain what residual or load-cycle observation would challenge the fit."),
                [(56000/(48*10*.7),"MPa",.01),(.02,"mm/N",.001)],"Subtract the two compliances to remove fixture deflection; back-substitute to recover the intercept. Check residuals or hysteresis.",
                ("Eliminate the unknown fixture compliance.","Respect the units and find the intercept.","Propose a third-length or reversibility test."),
                "l1 l2 i s1 s2","(l2**3-l1**3)/(48*i*(s2-s1))",[[10+j,30+j,4+j,.06,.3+.1*j] for j in range(8)],lambda l1,l2,i,s1,s2:(l2-l1)*(l2*l2+l2*l1+l1*l1)/(48*i*(s2-s1))),
        problem("engineering","coasting-flywheel","Derive dissipated energy between time 0 and t using inertia j, initial angular speed w and viscous time constant s. Infer s, then predict the dissipated energy at t=3 s.",
                ("A coasting rotor of inertia 2 kg m^2 starts at 10 rad/s. At t=4 s it turns at 3.67879441 rad/s.",
                 "The only torque is linear viscous drag. Inertia and drag coefficient are constant; kinetic energy equals half inertia times squared speed.",
                 "A rival model assumes constant friction torque. Give one observation that distinguishes the two laws."),
                [(4,"s",.01),(100*(1-math.exp(-1.5)),"J",.01)],"Integrate the linear torque balance; differentiate the energy or subtract final energy from initial energy. Constant torque gives a linear speed history.",
                ("Integrate the coast-down equation.","Use squared speed in energy loss.","Distinguish the two drag laws experimentally."),
                "j w s t","j*w**2*(1-exp(-2*t/s))/2",[[1+i/3,6+i,2+i*.4,1+i*.2] for i in range(8)],lambda j,w,s,t:j*(w*w-(w*math.exp(-t/s))**2)/2),
    ]


def bank(seed: int | None = None, variants: int = 5) -> list[dict]:
    if seed is None:
        return [dict(row,id=f"dc{i:02d}") for i,row in enumerate(calibration(),1)]
    if not 1 <= variants <= 10:
        raise ValueError("Choose 1 to 10 distinct instances per family")
    rng = random.Random(seed)
    rows = []
    for make in (modes,blur,depletion,recycle,ceramic,creep,feedback,feeder):
        seen: set[tuple[str,...]] = set()
        while len(seen) < variants:
            row = make(rng)
            key = tuple(exhibit["text"] for exhibit in row["evidence"])
            if key not in seen:
                seen.add(key)
                rows.append(row)
    rng.shuffle(rows)
    return [dict(row,id=f"dh{i:03d}") for i,row in enumerate(rows,1)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--public",action="store_true")
    mode.add_argument("--private",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.private:
        write_private_bank(args.out,bank(secrets.randbits(256)))
    else:
        write_rows(args.out,bank())
