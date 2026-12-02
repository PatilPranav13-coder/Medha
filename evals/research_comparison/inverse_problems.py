"""Blinded inverse problems with unseen check measurements and multi-output numerical rubrics."""
from __future__ import annotations

import argparse
import json
import math
import random
import secrets
from pathlib import Path

from .cases import write_private_bank

Result = tuple[float, str, float]


def case(family: str, field: str, task: str, exhibits: tuple[str, str, str], answers: list[Result],
         reference: str, criteria: tuple[str, str, str]) -> dict:
    units = ", ".join(unit for _, unit, _ in answers)
    return {"family": family, "category": field, "prompt": task + " Cite [E1], [E2] and [E3] where used. "
            f"End with {len(answers)} RESULT: <number> <unit> lines in the requested order. Use these units in order: {units}.",
            "evidence": [{"id": f"E{i}", "text": "Synthetic study exhibit. " + t} for i,t in enumerate(exhibits, 1)],
            "rubric": list(criteria), "reference_answer": reference,
            "checks": {"citations": ["E1","E2","E3"], "numbers": [
                {"value": value, "unit": unit, "atol": error} for value,unit,error in answers]}}


def physics(r: random.Random) -> list[dict]:
    # Measured widths are exact integers in a scaled Pythagorean triple.
    k, s = r.randint(3, 14), r.randint(1, 4)
    inst, obs, true = 3*k, 5*k, 4*k
    u = math.hypot(obs*s, inst*s)/true
    a, b, excess = r.randint(3, 10), r.randint(5, 13), r.choice([-3, 0, 4])
    return [
        case("ip-phys-instrument-width", "physics",
             "Infer the intrinsic Gaussian FWHM and its first-order standard uncertainty. Decide whether the conclusion about the second specimen is identifiable.",
             (f"Instrument FWHM = {inst} MHz. Observed FWHM = {obs} MHz. Each width estimate has independent standard uncertainty {s} MHz.",
              "Both profiles are Gaussian. The observed variance is the sum of the instrumental and intrinsic variances. FWHM is a fixed multiple of standard deviation.",
              f"A second specimen shows {inst-1} MHz observed width with the same nominal instrument. The operator reports an imaginary material linewidth."),
             [(true,"MHz",0.02),(u,"MHz",0.02)],
             f"Deconvolution gives {true} MHz. Propagate squared derivatives of sqrt(o²−i²), yielding {u:.4f} MHz. "
             "The second nominal difference of squares is negative. It cannot establish an intrinsic width; fit a nonnegative model with measurement uncertainty.",
             ("Derive the quadrature relation for widths.", "Propagate both independent errors through the square root.",
              "Identify an unresolved line and propose an uncertainty-aware bound or recalibration.")),
        case("ip-phys-cavity-loss-separation", "physics",
             "Infer distributed loss, fixed mirror loss and the signed third residual (observed minus predicted), in order. Explain what the check establishes.",
             (f"Two otherwise matched resonators have lengths 2 and 5 cm. Total round-trip losses are {4*a+b} and {10*a+b} ppm, respectively.",
              "In the weak-loss limit, total loss is a length-independent mirror term plus distributed loss for the complete round trip. Each cavity contains a uniform medium.",
              f"A third 7 cm resonator has loss {14*a+b+excess} ppm. The repeatability acceptance band is ±1 ppm around the point prediction."),
             [(a,"ppm/cm",0.01),(b,"ppm",0.01),(excess,"ppm",0.01)],
             f"The slope versus one-way length is {2*a}; divide by two for {a} ppm/cm. Subtraction gives {b} ppm at zero length. "
             f"The third residual is {excess} ppm, {'within' if abs(excess)<=1 else 'outside'} the band. It cannot distinguish contamination from changed mirrors.",
             ("Count both passes.", "Recover the intercept independently of distributed loss.",
              "Compare signed residual to the band; a failed prediction alone cannot isolate its cause."))]


def chemistry(r: random.Random) -> list[dict]:
    k, q, err = r.choice([0.25,0.5,1.0]), r.choice([30,60,90]), r.choice([-3,0,4])
    c1,c2,c3 = 1/k, 3/k, 2/k
    low,high = r.randint(12,26),r.randint(5,12)
    salt = r.choice([-4,0,5])
    return [
        case("ip-chem-saturating-isotherm", "chemistry",
             "Estimate saturation capacity and affinity from the calibration vials. Report the third vial's signed uptake residual (observed minus predicted) last and judge the fit.",
             (f"Equilibrium calibrations (C in mg/L, q in mg/g) are ({c1:g}, {q/2:g}) and ({c2:g}, {3*q/4:g}). Both sample the same solid at the same temperature.",
              "The model is q = Q K C/(1+K C). Two distinct calibration concentrations were specified before any other vial was opened.",
              f"A separate vial at {c3:g} mg/L has uptake {2*q/3+err:g} mg/g. An absolute residual greater than 1 mg/g fails the preregistered check."),
             [(q,"mg/g",0.02),(k,"L/mg",0.001),(err,"mg/g",0.02)],
             f"Fit C/q against C; slope is 1/Q and intercept 1/(QK). Q={q} and K={k}. The withheld prediction is {2*q/3:g} mg/g, "
             f"with residual {err} mg/g. {'Pass' if err==0 else 'Fail'} the specified check. Two fitted points cannot themselves validate the law.",
             ("Derive or solve both calibration equations.", "Predict the unopened vial and apply its threshold.",
              "Distinguish parameter fitting from model validation.")),
        case("ip-chem-mobility-transference", "chemistry",
             "Recover cation and anion contributions at the reference concentration. Report the independent transference number minus your prediction in percentage points and assess agreement.",
             (f"At the reference concentration the sum of cation and anion contributions to conductivity is {low+high} mS/m. "
              f"Their signed difference (cation minus anion) is {low-high} mS/m.",
              "Assume a binary monovalent electrolyte with no additional charge carriers. Cation transference is its contribution divided by the total.",
              f"A separate method estimates cation transference as {100*low/(low+high)+salt:.2f}%. Agreement requires absolute discrepancy at most 1 percentage point."),
             [(low,"mS/m",0.01),(high,"mS/m",0.01),(salt,"pp",0.015)],
             f"Add/subtract the sum and difference and halve. The inferred contributions are {low} and {high} mS/m. "
             f"The independent discrepancy is about {salt} percentage points, {'acceptable' if salt==0 else 'outside the band'}. Check the binary-carrier assumption and calibration.",
             ("Use the signed mobility contrast with the correct sign.", "Compute the dimensionless transference fraction.",
              "Apply the absolute percentage-point criterion and identify a confounder."))]


def materials(r: random.Random) -> list[dict]:
    k1,k2 = r.randint(3,8),r.randint(11,18)
    off=r.choice([-1,1])*r.randint(1,3)
    rad=math.hypot((k1-k2)/2,off)
    d=r.choice([0.5,1,2,4])
    ratio=r.choice([4,9,16])
    t1,t2=300,400
    gas=8.314
    energy=gas*math.log(ratio)/(1/t1-1/t2)/1000
    check=r.choice([0.8,1,1.2])
    return [
        case("ip-mat-rotated-conduction", "materials",
             "Infer the cross term and the largest principal conductivity. Explain which direction measurement would change sign under a coordinate reflection.",
             (f"On a flat coupon the effective conductivities along +x and +y are {k1} and {k2} W/(m K). "
              f"Along the (x+y) diagonal it is {(k1+k2)/2+off:g} W/(m K).",
              "With a symmetric in-plane tensor K and a unit test direction n, the measured quantity is n-transpose K n. Treat these readings as exact.",
              "A technician suspects the diagonal axis was marked (x−y) instead. There is no independent photograph of the axis marking."),
             [(off,"W/(m K)",0.005),((k1+k2)/2+rad,"W/(m K)",0.01)],
             f"The stated +45 degree reading gives Kxy={off}. The upper eigenvalue is half the trace plus sqrt(((Kxx−Kyy)/2)²+Kxy²). "
             "Swapping diagonals flips the inferred cross term and mirrors the principal axis, preserving both eigenvalues.",
             ("Use the unit diagonal and both off-diagonal contributions.", "Diagonalize the symmetric tensor.",
              "Separate reflection-sensitive axis orientation from invariant eigenvalues.")),
        case("ip-mat-arrhenius-midpoint", "materials",
             "Infer the activation energy, predict diffusivity at the reciprocal-temperature midpoint, then report the signed relative residual as a percentage of that prediction. Assess the single-regime interpretation.",
             (f"Diffusivities at 300 K and 400 K are {d:g} and {d*ratio:g} µm²/s. Use R = 8.314 J/(mol K).",
              "Assume D = A exp(−E/(RT)) within this range. The intended midpoint is halfway in 1/T. Treat the endpoint data as exact.",
              f"A fresh specimen measured at that reciprocal midpoint gives {d*math.sqrt(ratio)*check:g} µm²/s. The predeclared relative tolerance is 5% of the predicted value."),
             [(energy,"kJ/mol",0.02),(d*math.sqrt(ratio),"µm²/s",0.01),(100*(check-1),"%",0.02)],
             f"Use the log ratio and reciprocal-temperature difference to get {energy:.4f} kJ/mol. The midpoint diffusivity is the geometric mean. "
             f"The withheld relative residual is {100*(check-1):g}%. A discrepancy can signal a regime change or a specimen difference.",
             ("Use Kelvin and convert J to kJ.", "Interpolate in log diffusivity versus reciprocal temperature.",
              "Evaluate the independent relative residual and avoid unique causal attribution."))]


def engineering(r: random.Random) -> list[dict]:
    flow=r.randint(3,7)
    h=r.randint(6,14)
    pump,system = r.choice([1,2,3]),r.choice([1,2])
    intercept=h+(pump+system)*flow**2
    speed=r.choice([0.7,0.8,0.9])
    new=math.sqrt((intercept*speed**2-h)/(pump+system))
    ambient=r.randint(15,28)
    step=r.randint(8,18)
    leak=r.randint(2,6)
    check=r.choice([-3,0,4])
    return [
        case("ip-eng-pump-system-intersection", "engineering",
             "Solve the true operating flow at both speeds. Report the spreadsheet estimate minus true new flow as the third result, and explain why the discrepancy arises.",
             (f"The reference pump curve is H = {intercept} − {pump} Q² metres, Q in L/s. The system curve is H = {h} + {system} Q² metres.",
              f"At speed ratio s = {speed}, the affinity rule gives H_new(Q) = s² H_ref(Q/s). Piping and static lift stay fixed.",
              "A spreadsheet instead multiplies the old operating flow by s. Valves stay fixed and both operating points are on the forward-flow branch."),
             [(flow,"L/s",0.01),(new,"L/s",0.01),(flow*speed-new,"L/s",0.01)],
             f"Intersect the old curves to get {flow} L/s. The new pump intercept scales by s² while the static head stays {h} m. "
             f"The true new flow is {new:.4f}, below the spreadsheet estimate of {flow*speed:g} L/s.",
             ("Use the positive intersection.", "Transform the pump curve before intersecting the unaltered system curve.",
              "Calculate the spreadsheet error and explain the role of static lift.")),
        case("ip-eng-building-heat-loss", "engineering",
             "Identify the conductance and unmetered internal gain, then report the held-out heater-power residual (observed minus predicted) and assess its cause.",
             (f"With outdoors fixed at {ambient} °C, indoor excess temperatures of 5 and 9 K require metered heater powers "
              f"{5*step-leak} and {9*step-leak} W in steady state.",
              "Use the heat balance P_meter + G = U ΔT. U and the internal gain G are assumed constant across the two runs.",
              f"A new 12 K run requires {12*step-leak+check} W. The agreement band is ±1 W. Occupancy and air leakage were not independently monitored."),
             [(step,"W/K",0.02),(leak,"W",0.02),(check,"W",0.02)],
             f"The slope of metered power versus ΔT is {step} W/K and the intercept is −{leak} W. The third residual is {check} W. "
             "Changing gain and changing air leakage can mimic each other in a single residual.",
             ("Solve the slope and signed intercept.", "Use the third reading only for validation and apply its band.",
              "Propose an independent occupancy/gain or leakage measurement."))]


def decay_modes(r: random.Random) -> dict:
    fast, slow = r.choice([0.2, 0.3, 0.4]), r.choice([0.6, 0.7, 0.8])
    a, b, deviation = r.randint(12,31), r.randint(17,43), r.choice([-0.09,0.0,0.12])
    signal = [a*fast**n+b*slow**n for n in range(5)]
    return case("ip-phys-two-decay-modes","physics",
                "Infer the faster and slower per-interval retention factors and predict the fifth signal. Test the withheld reading and identify an ill-conditioned limit.",
                ("Four consecutive equally spaced signal readings from index zero in detector units: "
                 + ", ".join(f"{v:.6f}" for v in signal[:4]) + ". The dark offset has been independently removed.",
                 "Assume a sum of two positive exponential modes with distinct retention factors between zero and one. Neither amplitude is known.",
                 f"The untouched fifth reading is {signal[4]+deviation:.6f} units. Accept an absolute prediction error of at most 0.05 units."),
                [(fast,"1",0.001),(slow,"1",0.001),(signal[4],"units",0.005)],
                f"Fit S(n+2)=u S(n+1)−v S(n) to the first four readings. The roots of z²−u z+v are {fast} and {slow}. "
                f"The prediction is {signal[4]:.5f}. Observed minus predicted is {deviation:g}. As the roots coalesce or one amplitude vanishes the inverse problem loses rank.",
                ("Derive or justify the second-order recurrence.", "Recover both ordered roots and predict without fitting the fifth reading.",
                 "Apply the tolerance and discuss instability from nearly coincident rates or a weak component."))


def reversible_dye(r: random.Random) -> dict:
    retention=r.choice([0.4,0.5,0.6,0.7])
    fraction=r.choice([0.3,0.4,0.6,0.7])
    dt,baseline=r.choice([3,5,8,10]),r.randint(12,39)
    contrast=r.choice([150,200,250])
    total=-math.log(retention)/dt
    signals=[baseline+contrast*fraction*(1-retention**n) for n in range(4)]
    deviation=r.choice([0,3,-4])
    return case("ip-chem-reversible-colour-relaxation","chemistry",
                "Estimate forward and reverse rate constants from the first three readings, then predict the fourth signal. Evaluate the withheld result and a model limitation.",
                (f"A closed cuvette initially contains only dye A. At equal intervals of {dt} s, the readings starting at t=0 are "
                 + ", ".join(f"{v:.6f}" for v in signals[:3]) + " mAU.",
                 f"Only A ⇌ B interconversion occurs in the proposed first-order model. Pure B would read {baseline+contrast} mAU. Response is linear in the B fraction.",
                 f"The fourth measurement is {signals[3]+deviation:.6f} mAU. Absolute residuals above 1 mAU trigger investigation."),
                [(total*fraction,"1/s",0.0001),(total*(1-fraction),"1/s",0.0001),(signals[3],"mAU",0.02)],
                f"The ratio of successive increments gives retention {retention}. Extrapolate the asymptote, then use the pure-state calibration to obtain equilibrium B fraction {fraction}. "
                f"The sum of rates is {total:.6g} per second; split it by the equilibrium fractions. The fourth residual is {deviation} mAU. Drift or another absorbing state could invalidate the fit.",
                ("Recover relaxation from the ratio of increments and extrapolate the asymptote.", "Use equilibrium composition to split the rate sum with the correct direction.",
                 "Evaluate the reserved point and identify an alternative explanation for departure."))


def laminate(r: random.Random) -> dict:
    lower,upper=r.randint(2,7),r.randint(13,23)
    rich=r.choice([lower,upper])
    parallel=(lower+upper)/2
    normal=2*lower*upper/(lower+upper)
    confirm=0.75*rich+0.25*(lower+upper-rich)
    return case("ip-mat-laminate-permutation","materials",
                "Infer the lower and upper constituent conductivities, then assign the conductivity of the labeled amber layer. Explain the ambiguity before the second laminate was tested.",
                (f"An equal-thickness two-layer laminate gives {parallel:g} W/(m K) parallel to the layers and {normal:.7f} W/(m K) through the thickness.",
                 "Layers are homogeneous and isotropic. In-plane layers conduct in parallel and through-plane layers in series. Neglect interface resistance.",
                 f"A second laminate contains 75% amber by thickness. Its independent in-plane reading is {confirm:g} W/(m K). The same two constituents were used."),
                [(lower,"W/(m K)",0.01),(upper,"W/(m K)",0.01),(rich,"W/(m K)",0.01)],
                f"The arithmetic mean fixes the sum and the harmonic mean fixes the product once the sum is known. The two roots are {lower} and {upper}. "
                f"The equal-thickness data are symmetric under label exchange; the 75% mixture identifies amber as {rich}. Unknown interface resistance would change the inversion.",
                ("Derive the quadratic from the two effective readings.", "Show the label permutation fits the original specimen equally well.",
                 "Use the second specimen to discriminate the two assignments and state a physical limitation."))


def two_node_heat(r: random.Random) -> dict:
    capacity, link, sink, power = r.choice([10,15,20,25]), r.choice([2,3,4,5]), r.choice([3,4,6,8]), r.choice([12,18,24])
    slope=power/capacity
    curve=-link*power/capacity**2
    steady=power*(1/link+1/sink)
    return case("ip-eng-hidden-thermal-capacity","engineering",
                "Identify the heated-node capacity, the inter-node conductance and the sink conductance. Decide whether the hidden-node capacity follows from these observations and propose a discriminating measurement.",
                (f"A step of {power} W is applied only to node 1. Its initial slope is {slope:.7f} K/s and its initial curvature is {curve:.7f} K/s². At steady state its rise is {steady:.7f} K.",
                 "Both nodes begin at ambient. Node 1 connects only to node 2 through G12. Node 2 connects to ambient through G2. Use constant lumped capacities and linear conductances.",
                 "A second analyst asserts doubling the hidden-node capacity would halve the observed initial curvature. Only the listed derivatives and final temperature were retained."),
                [(capacity,"J/K",0.01),(link,"W/K",0.01),(sink,"W/K",0.01)],
                f"Initially C1=P/T1'={capacity}. The hidden node starts with zero slope, so G12=−C1 T1''/T1'={link}. "
                f"The steady rise gives G2={sink}. C2 cancels from all three observations. A later transient sample, higher derivative or the second-node transient can distinguish C2.",
                ("Derive the initial two slopes from the balances.", "Use initial curvature and steady thermal resistances separately.",
                 "Refute the capacity claim with an identifiability argument and specify a genuinely informative observation."))


def calibration() -> list[dict]:
    return [
        case("ip-cal-phys-waveguide", "physics", "Infer phase and group index. Explain the bias from using phase index for pulse delay.",
             ("In vacuum the wavelength is 1.50 µm. Inside the guide the phase wavelength is 0.75 µm.",
              "A 30 mm guide contributes a measured excess pulse delay of 150 ps relative to the same distance in vacuum. Set c = 3.00×10⁸ m/s.",
              "The pulse is narrowband; connector delays were independently removed."),
             [(2,"1",0.01),(2.5,"1",0.01)], "Phase index is 2. Vacuum flight is 100 ps; total delay is 250 ps. A phase-index delay estimate is short by 50 ps.",
             ("Use wavelength ratio.", "Add the vacuum transit time.", "Distinguish phase from group propagation.")),
        case("ip-cal-chem-partition", "chemistry", "Infer the partition coefficient and predict the mass remaining after two independent washes.",
             ("A single 10 mL organic wash of 20 mL water leaves half the original solute in water.",
              "The coefficient is organic over aqueous equilibrium concentration. Initial solute mass is 12 mg, liquid volumes remain fixed.",
              "The new procedure uses two successive fresh 5 mL organic washes. Neither organic phase is returned."),
             [(2,"1",0.01),(12*(2/3)**2,"mg",0.01)], "Mass conservation gives K=2. Each new wash retains two thirds, yielding 5.333 mg. Pooling the fresh washes as one changes the partition equilibrium.",
             ("Recover K using unequal volumes.", "Reset organic concentration for each wash.", "Explain why wash steps multiply.")),
        case("ip-cal-mat-dilatometry", "materials", "Estimate the true linear expansion coefficient and the uncorrected apparent coefficient.",
             ("Under a 50 K rise a specimen measuring 100 mm shows 75 µm apparent elongation.",
              "A reference of the same length shows 45 µm through the identical fixture; its known true coefficient is 5 µm/(m K).",
              "Fixture displacement is additive and repeatable for both specimens."),
             [(11,"µm/(m K)",0.01),(15,"µm/(m K)",0.01)], "Reference expands by 25 µm; the fixture adds 20 µm. The specimen expands by 55 µm, giving 11 rather than the apparent 15 µm/(m K).",
             ("Calculate true reference expansion.", "Subtract additive bias in length.", "Normalize by specimen length and temperature.")),
        case("ip-cal-eng-bypass", "engineering", "Infer bypass fraction and the overall heating power transferred to the fluid.",
             ("An insulated splitter feeds a heater path and a bypass path. All entering water is at 20 °C. The heater path exits at 60 °C.",
              "The well-mixed outlet reads 50 °C with total mass flow 0.20 kg/s. Take Cp=4.0 kJ/(kg K).",
              "Heat loss and pumping work are negligible. A proposed calculation applies the heater-path temperature rise to the total flow."),
             [(25,"%",0.01),(24,"kW",0.01)], "The hot-path fraction is 0.75 and bypass 25%. Total duty is 0.20×4×30=24 kW; applying 40 K to all water overstates duty.",
             ("Infer mixing fraction by enthalpy conservation.", "Compute heat using the full-stream outlet.", "Identify the wrong boundary in the proposed calculation.")),
    ]


def bank(seed: int | None = None, variants: int = 5) -> list[dict]:
    if seed is None:
        return [dict(row, id=f"ic{i:02d}") for i,row in enumerate(calibration(),1)]
    if not 1 <= variants <= 10:
        raise ValueError("Choose 1 to 10 distinct instances per family.")
    rng = random.Random(seed)
    selected = []
    for generate, challenge in ((physics,decay_modes),(chemistry,reversible_dye),
                                (materials,laminate),(engineering,two_node_heat)):
        seen: dict[str, set[str]] = {}
        while True:
            for row in [*generate(rng), challenge(rng)]:
                seen_family = seen.setdefault(row["family"], set())
                key = json.dumps(row["evidence"], sort_keys=True)
                if len(seen_family) < variants and key not in seen_family:
                    selected.append(row)
                    seen_family.add(key)
            if all(len(s) == variants for s in seen.values()):
                break
    rng.shuffle(selected)
    return [dict(row, id=f"ih{i:03d}") for i,row in enumerate(selected,1)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--public", action="store_true")
    mode.add_argument("--private", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.private:
        write_private_bank(args.out, bank(secrets.randbits(256)))
    else:
        with args.out.open("x", encoding="utf-8", newline="\n") as stream:
            for item in bank():
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
